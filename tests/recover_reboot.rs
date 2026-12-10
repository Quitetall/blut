// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Recovery after a reboot (#142, P142-durable) through the public CLI.
//!
//! The fixture jobs (tests/fixtures/recover, see its README) ran in boot
//! `boot-before`; `BLUT_BOOT_ID=boot-after` simulates the reboot.
//!
//! - `blut queue recover --dry-run --json` decides requeue, restore-paused,
//!   relaunch and fail for the four interrupted jobs, ignores the others and
//!   changes nothing;
//! - `blut plan resume` of a `plan run` job reruns only the nodes that are
//!   not served from the cache, and refuses once the recorded code identity
//!   is not this binary's;
//! - `blut plan resume` of a job whose at-most-once node was running marks
//!   the job failed with `interrupted by reboot: ...`;
//! - `blut queue install-recovery` writes the unit golden.
//!
//! The dry-run's stdout is read from a child process (this test binary run
//! again). Unix only: the state directories are pinned through XDG
//! variables, which Windows does not read.
#![cfg(unix)]
// The env lock is a std Mutex held across the awaited CLI calls, as in the
// other env-pinning tests; no other task contends for it.
#![allow(clippy::await_holding_lock)]

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use async_trait::async_trait;
use blut::framework::artifact::{Artifact, ContentHash};
use blut::framework::cookbook::{Cookbook, Registry};
use blut::framework::error::StageError;
use blut::framework::resource::Resource;
use blut::framework::stage::{ErasedStageCtor, Stage, StageContext};
use blut::recipes::recipe::RecipeDef;
use blut_types::semantics::StageSemantics;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// One test at a time: each mutates the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

const FIXTURES: &str = "tests/fixtures/recover";
const UNIT_GOLDEN: &str = include_str!("fixtures/recover/blut-recover.service");
const CHILD_ARGS_ENV: &str = "BLUT_RECOVER_TEST_CLI_ARGS";
const BEGIN: &str = "RECOVER-CLI-BEGIN";
const END: &str = "RECOVER-CLI-END";

const QUEUED: &str = "20261209-000000-000000001";
const PAUSED: &str = "20261209-000000-000000002";
const RUNNING: &str = "20261209-000000-000000003";
const ONCE: &str = "20261209-000000-000000004";

/// Holds the test lock and points every BLUT state directory into a temp dir
/// for the test's life, restoring the environment on drop.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(String, Option<std::ffi::OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new() -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let mut sandbox = Self {
            dir,
            saved: Vec::new(),
            _lock: lock,
        };
        // Nothing of the host's environment reaches a unit file or a run.
        for name in blut::schedule::ENVIRONMENT_ALLOWLIST {
            sandbox.unset(name);
        }
        let vars: Vec<(&str, std::ffi::OsString)> = vec![
            ("HOME", root.join("home").into()),
            ("BLUT_ADMISSION_DIR", root.join("admission").into()),
            ("BLUT_BROKER_CONFIG", root.join("absent-broker.toml").into()),
            ("LAMU_TRAIN_JOBS_DIR", root.join("jobs").into()),
            ("LAMU_TRAIN_DATA_DIR", root.join("data").into()),
            ("XDG_DATA_HOME", root.join("xdg-data").into()),
            ("XDG_CACHE_HOME", root.join("xdg-cache").into()),
            ("XDG_CONFIG_HOME", root.join("xdg-config").into()),
            ("XDG_STATE_HOME", root.join("xdg-state").into()),
            ("BLUT_NO_CONTAIN", "1".into()),
            ("BLUT_BOOT_ID", "boot-after".into()),
        ];
        for dir in ["home", "jobs", "work"] {
            std::fs::create_dir_all(root.join(dir)).unwrap();
        }
        for (key, value) in vars {
            sandbox.set(key, value);
        }
        sandbox
    }

    fn set(&mut self, key: &str, value: impl Into<std::ffi::OsString>) {
        self.saved.push((key.to_string(), std::env::var_os(key)));
        // SAFETY: TEST_LOCK serializes every env mutation in this binary.
        unsafe { std::env::set_var(key, value.into()) };
    }

    fn unset(&mut self, key: &str) {
        self.saved.push((key.to_string(), std::env::var_os(key)));
        // SAFETY: TEST_LOCK serializes every env mutation in this binary.
        unsafe { std::env::remove_var(key) };
    }

    fn root(&self) -> &Path {
        self.dir.path()
    }

    fn jobs(&self) -> PathBuf {
        self.root().join("jobs")
    }

    /// Copy the fixture jobs and pause records into the sandbox, filling in
    /// the work directory, this binary and its code identity.
    fn with_fixture_jobs(self) -> Self {
        let work = self.root().join("work");
        let binary = std::env::current_exe().unwrap();
        let identity: String = blut::framework::code_identity::current()
            .digest()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let fill = |text: String| {
            text.replace("<DIR>", work.to_str().unwrap())
                .replace("<BINARY>", binary.to_str().unwrap())
                .replace("<CODE_IDENTITY>", &identity)
        };
        copy_tree(&Path::new(FIXTURES).join("jobs"), &self.jobs(), &fill);
        copy_tree(
            &Path::new(FIXTURES).join("admission"),
            &self.root().join("admission"),
            &fill,
        );
        self
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..).rev() {
            // SAFETY: TEST_LOCK is still held.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(&key, value),
                    None => std::env::remove_var(&key),
                }
            }
        }
    }
}

fn copy_tree(from: &Path, to: &Path, fill: &dyn Fn(String) -> String) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &target, fill);
        } else {
            let text = std::fs::read_to_string(entry.path()).unwrap();
            std::fs::write(target, fill(text)).unwrap();
        }
    }
}

async fn blut_with(reg: Registry, args: &[&str]) -> anyhow::Result<()> {
    let argv: Vec<String> = std::iter::once("blut")
        .chain(args.iter().copied())
        .map(String::from)
        .collect();
    blut::cli::run_from(reg, argv).await
}

/// The child process: run the CLI with the arguments in `CHILD_ARGS_ENV`,
/// between two marker lines. A no-op in a normal test run.
#[test]
fn cli_child() {
    let Ok(args) = std::env::var(CHILD_ARGS_ENV) else {
        return;
    };
    let args: Vec<String> = serde_json::from_str(&args).unwrap();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    println!("\n{BEGIN}");
    let result = rt.block_on(blut::cli::run_from(Registry::new(), args));
    println!("{END}");
    if let Err(error) = result {
        eprintln!("child error: {error:#}");
        std::process::exit(1);
    }
}

/// The stdout of `args` run by the CLI in a child process.
fn run_cli(args: &[&str]) -> String {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "cli_child", "--nocapture", "--test-threads=1"])
        .env(CHILD_ARGS_ENV, serde_json::to_string(args).unwrap())
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
    assert!(
        out.status.success(),
        "blut {args:?} failed:\n{stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    stdout
        .split_once(&format!("\n{BEGIN}\n"))
        .and_then(|(_, rest)| rest.split_once(&format!("{END}\n")))
        .map(|(body, _)| body.to_string())
        .unwrap_or_else(|| panic!("no CLI output between the markers:\n{stdout}"))
}

#[test]
fn recover_dry_run_decides_per_job_and_changes_nothing() {
    let sandbox = Sandbox::new().with_fixture_jobs();
    let before = snapshot(&sandbox.jobs());

    let out = run_cli(&["blut", "queue", "recover", "--dry-run", "--json"]);
    let report: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(report["schema"], "blut.queue-recover/v1");
    assert_eq!(report["boot_id"], "boot-after");
    assert_eq!(report["dry_run"], true);
    let jobs = report["jobs"].as_array().unwrap();
    let decisions: Vec<(&str, &str)> = jobs
        .iter()
        .map(|j| {
            (
                j["job_id"].as_str().unwrap(),
                j["decision"].as_str().unwrap(),
            )
        })
        .collect();
    // ...005 runs in this boot and ...006 is done: neither is recovery's.
    assert_eq!(
        decisions,
        [
            (QUEUED, "requeue"),
            (PAUSED, "restore-paused"),
            (RUNNING, "relaunch"),
            (ONCE, "fail"),
        ]
    );
    assert_eq!(
        jobs[3]["message"],
        "interrupted by reboot: node 0 (deploy) is at-most-once"
    );
    assert!(jobs[3].get("relaunch").is_none());

    let binary = std::env::current_exe().unwrap();
    let relaunch = &jobs[2]["relaunch"];
    assert_eq!(relaunch["unit"], format!("blut-recover-{RUNNING}"));
    assert_eq!(
        relaunch["argv"],
        serde_json::json!([binary.to_str().unwrap(), "plan", "resume", RUNNING])
    );
    let actions = |job: &serde_json::Value| -> Vec<(String, String)> {
        job["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| {
                (
                    n["label"].as_str().unwrap().to_string(),
                    n["action"].as_str().unwrap().to_string(),
                )
            })
            .collect()
    };
    let pair = |l: &str, a: &str| (l.to_string(), a.to_string());
    assert_eq!(actions(&jobs[0]), [pair("build", "requeue")]);
    assert_eq!(actions(&jobs[1]), [pair("lint", "restore-paused")]);
    assert_eq!(
        actions(&jobs[2]),
        [pair("fetch", "done"), pair("train", "relaunch")]
    );
    assert_eq!(actions(&jobs[3]), [pair("deploy", "fail")]);

    assert_eq!(
        snapshot(&sandbox.jobs()),
        before,
        "a dry run writes nothing into any job directory"
    );

    // The text form names the same decisions.
    let text = run_cli(&["blut", "queue", "recover", "--dry-run"]);
    assert!(text.contains(&format!("{ONCE}  fail")), "{text}");
    assert!(
        text.ends_with("4 job(s) of an earlier boot: would resume 3, would fail 1, skip 0\n"),
        "{text}"
    );
}

/// Every file under `dir` with its contents, sorted by path.
fn snapshot(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else {
                let body = std::fs::read(&path).unwrap();
                out.push((path, body));
            }
        }
    }
    out.sort();
    out
}

#[tokio::test]
async fn resume_of_an_at_most_once_node_interrupted_by_reboot_fails_the_job() {
    let sandbox = Sandbox::new().with_fixture_jobs();
    let err = blut_with(Registry::new(), &["plan", "resume", ONCE])
        .await
        .expect_err("an at-most-once node that was running must not run again");
    assert!(
        format!("{err:#}").contains("interrupted by reboot: node 0 (deploy) is at-most-once"),
        "{err:#}"
    );
    let job = sandbox.jobs().join(ONCE);
    assert_eq!(
        std::fs::read_to_string(job.join("state")).unwrap(),
        "failed"
    );
    let record: serde_json::Value =
        serde_json::from_slice(&std::fs::read(job.join("recovery.json")).unwrap()).unwrap();
    assert_eq!(record["decision"], "fail");
}

#[tokio::test]
async fn install_recovery_writes_the_unit_golden() {
    let sandbox = Sandbox::new();
    blut_with(Registry::new(), &["queue", "install-recovery"])
        .await
        .unwrap();
    let path = sandbox
        .root()
        .join("xdg-config/systemd/user/blut-recover.service");
    let text = std::fs::read_to_string(&path).unwrap();
    let binary = std::env::current_exe().unwrap();
    let text = text
        .replace(binary.to_str().unwrap(), "<BINARY>")
        .replace(sandbox.root().to_str().unwrap(), "<ROOT>");
    assert!(
        text == UNIT_GOLDEN,
        "the unit differs from {FIXTURES}/blut-recover.service; update it only if the \
         change is intended.\n--- golden ---\n{UNIT_GOLDEN}--- actual ---\n{text}--- end ---"
    );
}

// ── `plan resume` of a `plan run` job ──────────────────────────────────────

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
struct CountArgs {
    /// Written to `<dir>/runs.log` each time the node runs.
    tag: String,
    dir: String,
}

impl CountArgs {
    /// Record a run, failing instead while `<dir>/fail-<tag>` exists.
    fn run(&self) -> Result<(), StageError> {
        let dir = Path::new(&self.dir);
        if dir.join(format!("fail-{}", self.tag)).exists() {
            return Err(StageError::BadInput(format!("{} told to fail", self.tag)));
        }
        use std::io::Write;
        let mut log = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("runs.log"))
            .map_err(|e| StageError::BadInput(e.to_string()))?;
        writeln!(log, "{}", self.tag).map_err(|e| StageError::BadInput(e.to_string()))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Num(u64);

impl Artifact for Num {
    const KIND: &'static str = "recover-reboot.num";
    const SCHEMA: u32 = 1;
    const INLINE: bool = true;

    fn content_hash(&self) -> ContentHash {
        ContentHash::of_bytes(&self.0.to_le_bytes())
    }

    fn primary_path(&self) -> &Path {
        Path::new("")
    }

    fn recompute_content_hash(&self) -> std::io::Result<ContentHash> {
        Ok(self.content_hash())
    }
}

/// A pure root: cached once it has run.
struct Source;

#[async_trait]
impl Stage for Source {
    const NAME: &'static str = "rr_source";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = ();
    type Output = Num;
    type Args = CountArgs;

    async fn run(&self, _: &StageContext, _: (), args: &CountArgs) -> Result<Num, StageError> {
        args.run()?;
        Ok(Num(1))
    }
}

/// An at-least-once step its stage never caches: it runs on every resume.
struct Effect;

#[async_trait]
impl Stage for Effect {
    const NAME: &'static str = "rr_effect";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const DETERMINISTIC: bool = false;
    const SEMANTICS: Option<StageSemantics> = Some(StageSemantics::COMMAND_DEFAULT);
    type Input = Num;
    type Output = Num;
    type Args = CountArgs;

    async fn run(&self, _: &StageContext, input: Num, args: &CountArgs) -> Result<Num, StageError> {
        args.run()?;
        Ok(Num(input.0 + 1))
    }

    fn cacheable(&self, _: &CountArgs) -> bool {
        false
    }
}

/// A pure step.
struct Step;

#[async_trait]
impl Stage for Step {
    const NAME: &'static str = "rr_step";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = Num;
    type Output = Num;
    type Args = CountArgs;

    async fn run(&self, _: &StageContext, input: Num, args: &CountArgs) -> Result<Num, StageError> {
        args.run()?;
        Ok(Num(input.0 + 1))
    }
}

struct ResumeCookbook;

impl Cookbook for ResumeCookbook {
    fn name(&self) -> &'static str {
        "recover-reboot"
    }

    fn recipes(&self) -> &'static [&'static RecipeDef] {
        &[]
    }

    fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
        static STAGES: &[(&str, ErasedStageCtor)] = &[
            ("rr_source", || std::sync::Arc::new(Source)),
            ("rr_effect", || std::sync::Arc::new(Effect)),
            ("rr_step", || std::sync::Arc::new(Step)),
        ];
        STAGES
    }
}

fn resume_registry() -> Registry {
    let mut reg = Registry::new();
    reg.register(Box::new(ResumeCookbook));
    reg
}

/// How often each tag ran, from `runs.log`.
fn runs(dir: &Path) -> std::collections::BTreeMap<String, usize> {
    let mut out = std::collections::BTreeMap::new();
    for line in std::fs::read_to_string(dir.join("runs.log"))
        .unwrap_or_default()
        .lines()
    {
        *out.entry(line.to_string()).or_default() += 1;
    }
    out
}

/// The node indices with a `kind` event in the job's status log.
fn nodes_with(job: &Path, kind: &str) -> Vec<u64> {
    let mut out: Vec<u64> = std::fs::read_to_string(job.join("status.jsonl"))
        .unwrap()
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter(|event| event["kind"] == kind)
        .filter_map(|event| event["node_idx"].as_u64())
        .collect();
    out.sort_unstable();
    out
}

#[tokio::test]
async fn plan_resume_reruns_only_the_uncached_nodes_and_refuses_changed_code() {
    let sandbox = Sandbox::new();
    let work = sandbox.root().join("work");
    let dir = work.to_str().unwrap();
    let args = |tag: &str| serde_json::json!({"tag": tag, "dir": dir});
    // a -> u -> b -> c; b fails on the first run.
    let spec = serde_json::json!({
        "name": "resume-me",
        "nodes": [
            {"stage": "rr_source", "args": args("a")},
            {"stage": "rr_effect", "args": args("u")},
            {"stage": "rr_step", "args": args("b")},
            {"stage": "rr_step", "args": args("c")},
        ],
        "edges": [[0, 1], [1, 2], [2, 3]],
        "expansions": [],
        "version": 1,
    });
    let spec_path = work.join("spec.json");
    std::fs::write(&spec_path, spec.to_string()).unwrap();
    std::fs::write(work.join("fail-b"), "").unwrap();

    let first = blut_with(
        resume_registry(),
        &["plan", "run", spec_path.to_str().unwrap()],
    )
    .await;
    assert!(first.is_err(), "b fails the first run");
    let job_ids: Vec<String> = std::fs::read_dir(sandbox.jobs())
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    assert_eq!(job_ids.len(), 1, "{job_ids:?}");
    let job_id = job_ids[0].clone();
    let job = sandbox.jobs().join(&job_id);
    assert!(job.join("planspec.json").is_file() && job.join("launch.json").is_file());
    assert_eq!(
        std::fs::read_to_string(job.join("state")).unwrap(),
        "failed"
    );
    let expected = |pairs: &[(&str, usize)]| -> std::collections::BTreeMap<String, usize> {
        pairs.iter().map(|(t, n)| (t.to_string(), *n)).collect()
    };
    assert_eq!(runs(&work), expected(&[("a", 1), ("u", 1)]));

    std::fs::remove_file(work.join("fail-b")).unwrap();
    blut_with(resume_registry(), &["plan", "resume", &job_id])
        .await
        .unwrap();
    assert_eq!(std::fs::read_to_string(job.join("state")).unwrap(), "done");
    // a came from the cache; u (never cached) ran again; b and c ran.
    assert_eq!(
        runs(&work),
        expected(&[("a", 1), ("b", 1), ("c", 1), ("u", 2)])
    );
    assert_eq!(nodes_with(&job, "stage_skipped"), [0]);

    // A launch record from other code is refused, and the job is untouched.
    let launch_path = job.join("launch.json");
    let mut launch: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&launch_path).unwrap()).unwrap();
    launch["code_identity"] = serde_json::json!("00".repeat(32));
    std::fs::write(&launch_path, launch.to_string()).unwrap();
    let err = blut_with(resume_registry(), &["plan", "resume", &job_id])
        .await
        .expect_err("changed code must be refused");
    assert!(
        format!("{err:#}").contains("code changed since launch; start a new run"),
        "{err:#}"
    );
    assert_eq!(std::fs::read_to_string(job.join("state")).unwrap(), "done");
    assert_eq!(
        runs(&work),
        expected(&[("a", 1), ("b", 1), ("c", 1), ("u", 2)])
    );
}
