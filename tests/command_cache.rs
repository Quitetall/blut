// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Command-node caching end to end (#143, P143-cmd).
//!
//! A command DAG file is lowered with `commands::dag_file::lower_file` and
//! run twice with `blut plan run SPEC --shared-cache` (the global cache is
//! the local tier both runs share), or with `blut run FILE` and
//! `BLUT_REMOTE_CACHE` for the remote tier. Each run gets its own job
//! directory; the tests read `status.jsonl`, the node's
//! `logs/<idx>-command/cache_hit.json` and the files in the work directory.
//!
//! Every test runs the CLI in-process with BLUT's state directories pinned
//! to a temp dir and containment off (`BLUT_NO_CONTAIN=1`). Unix only: the
//! commands are `sh` scripts.
#![cfg(unix)]

mod support;

use std::collections::BTreeSet;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use blut::framework::cookbook::Catalog;

/// One test at a time: each mutates the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

/// Holds the test lock and points every BLUT state directory, the global
/// cache included, into a temp dir for the test's life.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(String, Option<OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new() -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        std::fs::create_dir_all(root.join("home")).unwrap();
        std::fs::create_dir_all(root.join("work")).unwrap();
        let mut sandbox = Self {
            dir,
            saved: Vec::new(),
            _lock: lock,
        };
        let vars: Vec<(&str, Option<OsString>)> = vec![
            ("HOME", Some(root.join("home").into())),
            ("BLUT_ADMISSION_DIR", Some(root.join("admission").into())),
            (
                "BLUT_BROKER_CONFIG",
                Some(root.join("absent-broker.toml").into()),
            ),
            ("LAMU_TRAIN_JOBS_DIR", Some(root.join("jobs").into())),
            ("LAMU_TRAIN_DATA_DIR", Some(root.join("data").into())),
            (
                "LAMU_TRAIN_CACHE_DIR",
                Some(root.join("global-cache").into()),
            ),
            ("XDG_DATA_HOME", Some(root.join("xdg-data").into())),
            ("XDG_CACHE_HOME", Some(root.join("xdg-cache").into())),
            ("XDG_CONFIG_HOME", Some(root.join("xdg-config").into())),
            ("XDG_STATE_HOME", Some(root.join("xdg-state").into())),
            ("BLUT_NO_CONTAIN", Some("1".into())),
            ("CUDA_VISIBLE_DEVICES", Some("".into())),
            ("BLUT_REMOTE_CACHE", None),
        ];
        for (key, value) in vars {
            sandbox.set(key, value);
        }
        sandbox
    }

    /// Set (or, with `None`, remove) `key` for the test's life.
    fn set(&mut self, key: &str, value: Option<OsString>) {
        self.saved.push((key.to_string(), std::env::var_os(key)));
        // SAFETY: TEST_LOCK serializes every env mutation in this binary.
        unsafe {
            match value {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }

    /// The work directory the DAG files and their commands live in.
    fn work(&self) -> PathBuf {
        self.path().join("work")
    }

    /// Write `name` with `body` into the work directory.
    fn write(&self, name: &str, body: &str) -> PathBuf {
        let path = self.work().join(name);
        std::fs::write(&path, body).unwrap();
        path
    }

    fn jobs(&self) -> BTreeSet<PathBuf> {
        match std::fs::read_dir(self.path().join("jobs")) {
            Ok(entries) => entries
                .map(|entry| entry.unwrap().path())
                .filter(|path| path.is_dir())
                .collect(),
            Err(_) => BTreeSet::new(),
        }
    }

    /// Lower the DAG file `name` (in the work directory) to a PlanSpec file.
    fn planspec(&self, name: &str, body: &str) -> PathBuf {
        let file = self.write(name, body);
        let spec = blut::commands::dag_file::lower_file(&file).expect("the DAG lowers");
        let path = file.with_extension("json");
        std::fs::write(&path, serde_json::to_vec(&spec).unwrap()).unwrap();
        path
    }

    /// Run the CLI with `args` and return its result and the one job it
    /// created.
    async fn run(&self, args: &[&OsStr]) -> (anyhow::Result<()>, PathBuf) {
        let before = self.jobs();
        let argv: Vec<OsString> = std::iter::once(OsString::from("blut"))
            .chain(args.iter().map(|arg| arg.to_os_string()))
            .collect();
        let result = blut::cli::run_from(Catalog::new(), argv).await;
        let created: Vec<PathBuf> = self.jobs().difference(&before).cloned().collect();
        assert_eq!(created.len(), 1, "one new job: {created:?}");
        (result, created.into_iter().next().unwrap())
    }

    /// `blut plan run SPEC --shared-cache`, which must succeed.
    async fn plan_run(&self, spec: &Path) -> PathBuf {
        let args = [
            OsStr::new("plan"),
            OsStr::new("run"),
            spec.as_os_str(),
            OsStr::new("--shared-cache"),
        ];
        let (result, job) = self.run(&args).await;
        result.expect("plan run succeeds");
        job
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

/// Every line of `job`'s status.jsonl.
fn status_lines(job: &Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(job.join("status.jsonl"))
        .expect("status.jsonl")
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

/// How node `idx` ended in `job`: `ran`, or `skipped:<tier>`.
fn outcome(job: &Path, idx: u64) -> String {
    let lines = status_lines(job);
    let of = |kind: &str| {
        lines
            .iter()
            .find(|line| line["kind"] == kind && line["node_idx"] == idx)
            .cloned()
    };
    match (of("stage_end"), of("stage_skipped")) {
        (Some(_), None) => "ran".into(),
        (None, Some(skipped)) => format!("skipped:{}", skipped["tier"].as_str().unwrap_or("?")),
        other => panic!("node {idx} in {}: {other:?}", job.display()),
    }
}

/// `logs/<idx>-command/cache_hit.json` of `job`, if the node was a hit.
fn cache_hit(job: &Path, idx: u64) -> Option<serde_json::Value> {
    let path = job.join(format!("logs/{idx}-command/cache_hit.json"));
    std::fs::read(path)
        .ok()
        .map(|bytes| serde_json::from_slice(&bytes).unwrap())
}

/// How many times the commands appended to `runs.log`.
fn runs(sandbox: &Sandbox) -> usize {
    std::fs::read_to_string(sandbox.work().join("runs.log"))
        .map(|log| log.lines().count())
        .unwrap_or(0)
}

/// Every file under `root` whose bytes contain `needle`.
fn files_containing(root: &Path, needle: &[u8]) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            if kind.is_dir() {
                stack.push(path);
            } else if kind.is_file()
                && std::fs::read(&path)
                    .is_ok_and(|bytes| bytes.windows(needle.len()).any(|w| w == needle))
            {
                found.push(path);
            }
        }
    }
    found
}

/// One `sh` node that concatenates `a.txt` and `b.txt` into `out.txt`,
/// writes `dist/` and counts its runs in `runs.log` (not an output). It
/// copies `dist/tool` from `tool.sh`: written in the command (`printf
/// '#!/bin/sh\n'`), a shebang is text the judge cannot read, and it would
/// make every launch of it Restricted (docs/EXPORT_BOUNDARY.md §3.3), while a
/// launch whose remote tier is tested must be Open.
const CONCAT: &str = r#"
version = 1

[[node]]
id = "concat"
sh = "echo run >> runs.log && cat a.txt b.txt > out.txt && mkdir -p dist && cp tool.sh dist/tool && chmod 755 dist/tool"
inputs = ["a.txt", "b.txt"]
outputs = ["out.txt", "dist"]
"#;

fn concat_inputs(sandbox: &Sandbox) {
    sandbox.write("a.txt", "alpha\n");
    sandbox.write("b.txt", "beta\n");
    sandbox.write("tool.sh", "#!/bin/sh\n");
}

#[tokio::test]
async fn a_second_run_is_a_local_hit_that_restores_deleted_outputs() {
    let sandbox = Sandbox::new();
    concat_inputs(&sandbox);
    let spec = sandbox.planspec("concat.toml", CONCAT);
    let out = sandbox.work().join("out.txt");

    let first = sandbox.plan_run(&spec).await;
    assert_eq!(outcome(&first, 0), "ran");
    assert_eq!(std::fs::read_to_string(&out).unwrap(), "alpha\nbeta\n");
    assert_eq!(cache_hit(&first, 0), None);

    std::fs::remove_file(&out).unwrap();
    std::fs::remove_dir_all(sandbox.work().join("dist")).unwrap();
    let second = sandbox.plan_run(&spec).await;
    assert_eq!(outcome(&second, 0), "skipped:local");
    assert_eq!(runs(&sandbox), 1, "the command ran once");
    assert_eq!(std::fs::read_to_string(&out).unwrap(), "alpha\nbeta\n");
    let tool = sandbox.work().join("dist/tool");
    assert_eq!(std::fs::read_to_string(&tool).unwrap(), "#!/bin/sh\n");
    use std::os::unix::fs::PermissionsExt as _;
    assert_eq!(
        std::fs::metadata(&tool).unwrap().permissions().mode() & 0o777,
        0o755
    );
    assert_eq!(
        cache_hit(&second, 0),
        Some(serde_json::json!({ "tier": "local", "restored": 2 }))
    );
    assert!(
        !second.join("logs/0-command/attempt-1").exists(),
        "a hit runs no attempt"
    );
}

/// Run `spec` once and record how its node ended under `label`.
async fn step(sandbox: &Sandbox, spec: &Path, label: &str, outcomes: &mut Vec<String>) {
    let job = sandbox.plan_run(spec).await;
    outcomes.push(format!("{label}: {}", outcome(&job, 0)));
}

#[tokio::test]
async fn a_changed_input_env_value_or_toolchain_misses() {
    let mut sandbox = Sandbox::new();
    concat_inputs(&sandbox);
    sandbox.set("P143_CMD_PASSED", Some("one".into()));
    let tool = sandbox.write("tool", "#!/bin/sh\necho tool 1.0\n");
    use std::os::unix::fs::PermissionsExt as _;
    std::fs::set_permissions(&tool, std::fs::Permissions::from_mode(0o755)).unwrap();
    let dag =
        format!("{CONCAT}env_pass = [\"P143_CMD_PASSED\"]\ntoolchain = [\"./tool --version\"]\n");
    let spec = sandbox.planspec("concat.toml", &dag);

    let mut outcomes = Vec::new();
    step(&sandbox, &spec, "first", &mut outcomes).await;
    step(&sandbox, &spec, "again", &mut outcomes).await;
    std::fs::write(sandbox.work().join("b.txt"), "BETA\n").unwrap();
    step(&sandbox, &spec, "input changed", &mut outcomes).await;
    step(&sandbox, &spec, "again", &mut outcomes).await;
    sandbox.set("P143_CMD_PASSED", Some("two".into()));
    step(&sandbox, &spec, "env_pass value changed", &mut outcomes).await;
    step(&sandbox, &spec, "again", &mut outcomes).await;
    // A new program file (another size): probed again, other stdout.
    std::fs::write(&tool, "#!/bin/sh\necho tool 1.10\n").unwrap();
    step(&sandbox, &spec, "toolchain changed", &mut outcomes).await;
    step(&sandbox, &spec, "again", &mut outcomes).await;

    assert_eq!(
        outcomes,
        [
            "first: ran",
            "again: skipped:local",
            "input changed: ran",
            "again: skipped:local",
            "env_pass value changed: ran",
            "again: skipped:local",
            "toolchain changed: ran",
            "again: skipped:local",
        ]
    );
    assert_eq!(
        std::fs::read_to_string(sandbox.work().join("out.txt")).unwrap(),
        "alpha\nBETA\n"
    );
}

#[tokio::test]
async fn a_literal_env_change_misses() {
    let sandbox = Sandbox::new();
    concat_inputs(&sandbox);
    let one = sandbox.planspec("one.toml", &format!("{CONCAT}env = {{ MODE = \"one\" }}\n"));
    let two = sandbox.planspec("two.toml", &format!("{CONCAT}env = {{ MODE = \"two\" }}\n"));
    let first = sandbox.plan_run(&one).await;
    let second = sandbox.plan_run(&two).await;
    let third = sandbox.plan_run(&one).await;
    assert_eq!(
        [outcome(&first, 0), outcome(&second, 0), outcome(&third, 0)],
        ["ran", "ran", "skipped:local"]
    );
}

#[tokio::test]
async fn cache_never_always_runs() {
    let sandbox = Sandbox::new();
    concat_inputs(&sandbox);
    let spec = sandbox.planspec("never.toml", &format!("{CONCAT}cache = \"never\"\n"));
    let first = sandbox.plan_run(&spec).await;
    let second = sandbox.plan_run(&spec).await;
    assert_eq!([outcome(&first, 0), outcome(&second, 0)], ["ran", "ran"]);
    assert_eq!(runs(&sandbox), 2);
    assert_eq!(cache_hit(&second, 0), None);
}

#[tokio::test]
async fn a_corrupted_payload_is_quarantined_and_the_node_reruns() {
    let sandbox = Sandbox::new();
    concat_inputs(&sandbox);
    let spec = sandbox.planspec("concat.toml", CONCAT);
    sandbox.plan_run(&spec).await;

    // Flip the last byte of every stored content object.
    let global = sandbox.path().join("global-cache");
    let mut objects = Vec::new();
    let mut stack = vec![global.clone()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else if path.components().any(|c| c.as_os_str() == "artifacts") {
                objects.push(path);
            }
        }
    }
    assert!(!objects.is_empty(), "the first run stored its output");
    for object in &objects {
        let mut bytes = std::fs::read(object).unwrap();
        *bytes.last_mut().unwrap() ^= 0xff;
        std::fs::write(object, bytes).unwrap();
    }
    std::fs::remove_file(sandbox.work().join("out.txt")).unwrap();

    let second = sandbox.plan_run(&spec).await;
    assert_eq!(outcome(&second, 0), "ran", "a corrupt entry is a miss");
    assert_eq!(runs(&sandbox), 2);
    assert_eq!(
        std::fs::read_to_string(sandbox.work().join("out.txt")).unwrap(),
        "alpha\nbeta\n"
    );
    // The launch's custody partition (`custody-v2/{open,restricted}`,
    // docs/EXPORT_BOUNDARY.md §10) holds its quarantine.
    let quarantined: usize = ["open", "restricted"]
        .iter()
        .map(|side| {
            std::fs::read_dir(global.join("custody-v2").join(side).join("quarantine"))
                .map(|entries| entries.count())
                .unwrap_or(0)
        })
        .sum();
    assert!(quarantined > 0, "the corrupt entry was quarantined");

    let third = sandbox.plan_run(&spec).await;
    assert_eq!(
        outcome(&third, 0),
        "skipped:local",
        "the rerun stored a good entry"
    );
}

#[tokio::test]
async fn a_secret_env_value_never_reaches_the_cache_or_the_job() {
    let mut sandbox = Sandbox::new();
    concat_inputs(&sandbox);
    // An Open launch (the remote tier is only an Open one's): it reads
    // the work directory and the checkout it is launched from (its
    // project label), both declared open.
    support::custody::declare_open_roots(
        sandbox.path(),
        &[&sandbox.work(), support::custody::checkout()],
    );
    let secret = format!("p143-cmd-secret-{}", std::process::id());
    sandbox.set("P143_CMD_SECRET", Some(secret.clone().into()));
    sandbox.set(
        "BLUT_REMOTE_CACHE",
        Some(sandbox.path().join("remote").into()),
    );
    let dag = r#"
version = 1

[[node]]
id = "uses-secret"
sh = "test -n \"$P143_CMD_SECRET\" && echo run >> runs.log && cat a.txt b.txt > out.txt"
inputs = ["a.txt", "b.txt"]
outputs = ["out.txt"]
env_pass = ["P143_CMD_SECRET"]
"#;
    let spec = sandbox.planspec("secret.toml", dag);
    let first = sandbox.plan_run(&spec).await;
    let second = sandbox.plan_run(&spec).await;
    assert_eq!(
        [outcome(&first, 0), outcome(&second, 0)],
        ["ran", "skipped:local"]
    );
    assert!(
        sandbox.path().join("remote").is_dir(),
        "the remote tier was written"
    );
    let leaks = files_containing(sandbox.path(), secret.as_bytes());
    assert!(leaks.is_empty(), "the secret leaked into {leaks:?}");
}

/// `blut run FILE` twice with a remote tier: each run has a fresh job
/// cache, so the second hit comes from the remote tier.
#[tokio::test]
async fn blut_run_hits_the_remote_tier_from_a_fresh_job() {
    let mut sandbox = Sandbox::new();
    concat_inputs(&sandbox);
    // An Open launch (the remote tier is only an Open one's): it reads
    // the work directory and the checkout it is launched from (its
    // project label), both declared open.
    support::custody::declare_open_roots(
        sandbox.path(),
        &[&sandbox.work(), support::custody::checkout()],
    );
    sandbox.set(
        "BLUT_REMOTE_CACHE",
        Some(sandbox.path().join("remote").into()),
    );
    let file = sandbox.write("concat.toml", CONCAT);
    let args = [OsStr::new("run"), file.as_os_str()];
    let (result, first) = sandbox.run(&args).await;
    result.expect("the first run succeeds");
    std::fs::remove_file(sandbox.work().join("out.txt")).unwrap();
    let (result, second) = sandbox.run(&args).await;
    result.expect("the second run succeeds");
    assert_eq!(
        [outcome(&first, 0), outcome(&second, 0)],
        ["ran", "skipped:remote"]
    );
    assert_eq!(
        cache_hit(&second, 0),
        Some(serde_json::json!({ "tier": "remote", "restored": 2 }))
    );
    assert_eq!(
        std::fs::read_to_string(sandbox.work().join("out.txt")).unwrap(),
        "alpha\nbeta\n"
    );
}

#[tokio::test]
async fn a_node_without_outputs_is_never_cached() {
    let sandbox = Sandbox::new();
    concat_inputs(&sandbox);
    let dag = r#"
version = 1

[[node]]
id = "side-effect"
sh = "echo run >> runs.log"
inputs = ["a.txt"]
"#;
    let spec = sandbox.planspec("plain.toml", dag);
    let first = sandbox.plan_run(&spec).await;
    let second = sandbox.plan_run(&spec).await;
    assert_eq!([outcome(&first, 0), outcome(&second, 0)], ["ran", "ran"]);
    assert_eq!(runs(&sandbox), 2);
}

#[tokio::test]
async fn a_glob_input_is_refused_naming_the_deferral() {
    let sandbox = Sandbox::new();
    concat_inputs(&sandbox);
    let file = sandbox.write(
        "glob.toml",
        "version = 1\n\n[[node]]\nid = \"g\"\nsh = \"cat *.txt > out.txt\"\ninputs = [\"*.txt\"]\noutputs = [\"out.txt\"]\n",
    );
    let (result, job) = sandbox.run(&[OsStr::new("run"), file.as_os_str()]).await;
    let err = result.expect_err("a glob input fails the node");
    assert_eq!(blut::cli::exit_code_of(&err), 1, "{err:#}");
    let failed = status_lines(&job)
        .into_iter()
        .find(|line| line["kind"] == "stage_failed")
        .expect("the node failed");
    let message = failed["error"].as_str().unwrap_or_default();
    assert!(
        message.contains("*.txt") && message.contains("deferred"),
        "{failed}"
    );
    assert!(!sandbox.work().join("out.txt").exists(), "nothing ran");
}

/// `blut run --shared-cache FILE` twice: the second run hits the global
/// cache, as `blut plan run SPEC --shared-cache` does, with no remote tier.
#[tokio::test]
async fn blut_run_shared_cache_hits_the_global_cache() {
    let sandbox = Sandbox::new();
    concat_inputs(&sandbox);
    let file = sandbox.write("concat.toml", CONCAT);
    let args = [
        OsStr::new("run"),
        OsStr::new("--shared-cache"),
        file.as_os_str(),
    ];
    let (result, first) = sandbox.run(&args).await;
    result.expect("the first run succeeds");
    std::fs::remove_file(sandbox.work().join("out.txt")).unwrap();
    let (result, second) = sandbox.run(&args).await;
    result.expect("the second run succeeds");
    assert_eq!(
        [outcome(&first, 0), outcome(&second, 0)],
        ["ran", "skipped:local"]
    );
    assert_eq!(runs(&sandbox), 1, "the command ran once");
    assert_eq!(
        std::fs::read_to_string(sandbox.work().join("out.txt")).unwrap(),
        "alpha\nbeta\n"
    );

    // Without the flag, a fresh job has only its own cache: a miss.
    let plain = [OsStr::new("run"), file.as_os_str()];
    let (result, third) = sandbox.run(&plain).await;
    result.expect("the third run succeeds");
    assert_eq!(outcome(&third, 0), "ran");
}

/// Write the CONCAT node and its inputs into `dir`, and lower it there.
fn concat_checkout(dir: &Path) -> PathBuf {
    std::fs::create_dir_all(dir.join("sub")).unwrap();
    std::fs::write(dir.join("sub/a.txt"), "alpha\n").unwrap();
    std::fs::write(dir.join("sub/b.txt"), "beta\n").unwrap();
    std::fs::write(dir.join("sub/tool.sh"), "#!/bin/sh\n").unwrap();
    let file = dir.join("sub/concat.toml");
    std::fs::write(&file, CONCAT).unwrap();
    let spec = blut::commands::dag_file::lower_file(&file).expect("the DAG lowers");
    let path = file.with_extension("json");
    std::fs::write(&path, serde_json::to_vec(&spec).unwrap()).unwrap();
    path
}

/// The same repository checked out at two paths: a command node's key holds
/// its `cwd` relative to the repository root, so the second checkout hits.
#[tokio::test]
async fn the_same_repository_at_another_path_hits() {
    let sandbox = Sandbox::new();
    let (a, b) = (sandbox.work().join("a"), sandbox.work().join("b"));
    for checkout in [&a, &b] {
        // A `.git` file, as a git worktree has, marks the root too.
        std::fs::create_dir_all(checkout).unwrap();
        std::fs::write(checkout.join(".git"), "gitdir: /elsewhere\n").unwrap();
    }
    let first = sandbox.plan_run(&concat_checkout(&a)).await;
    let second = sandbox.plan_run(&concat_checkout(&b)).await;
    assert_eq!(
        [outcome(&first, 0), outcome(&second, 0)],
        ["ran", "skipped:local"]
    );
    assert_eq!(
        std::fs::read_to_string(b.join("sub/out.txt")).unwrap(),
        "alpha\nbeta\n",
        "the hit restored the output into the second checkout"
    );

    // Another directory inside the repository is another key.
    std::fs::rename(b.join("sub"), b.join("other")).unwrap();
    let file = b.join("other/concat.toml");
    let spec = blut::commands::dag_file::lower_file(&file).expect("the DAG lowers");
    let moved = file.with_extension("json");
    std::fs::write(&moved, serde_json::to_vec(&spec).unwrap()).unwrap();
    let third = sandbox.plan_run(&moved).await;
    assert_eq!(outcome(&third, 0), "ran");
}

/// Outside a repository the key keeps the absolute `cwd`: the same files at
/// another path miss. An entry made outside a repository is not found once
/// the directory becomes one; the node runs, and nothing fails.
#[tokio::test]
async fn outside_a_repository_another_path_misses_and_old_entries_miss() {
    let sandbox = Sandbox::new();
    let (a, b) = (sandbox.work().join("a"), sandbox.work().join("b"));
    let first = sandbox.plan_run(&concat_checkout(&a)).await;
    let second = sandbox.plan_run(&concat_checkout(&b)).await;
    assert_eq!([outcome(&first, 0), outcome(&second, 0)], ["ran", "ran"]);

    std::fs::create_dir_all(a.join(".git")).unwrap();
    let third = sandbox.plan_run(&concat_checkout(&a)).await;
    assert_eq!(outcome(&third, 0), "ran", "the absolute-cwd entry misses");
    let fourth = sandbox.plan_run(&concat_checkout(&a)).await;
    assert_eq!(outcome(&fourth, 0), "skipped:local");
}
