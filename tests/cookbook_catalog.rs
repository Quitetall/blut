// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! CF-catalog: installing cookbooks, lowering their nodes into plans, the
//! launch path, and `blut cookbook check` (docs/EXPERIMENTS.md §9
//! "CF-catalog").
//!
//! The cookbooks are tests/fixtures/cookbooks/catalog/{tinyclf,other}; each
//! test copies them into a sandbox. CLI cases run the CLI in a child process
//! (`cli_child`), with every BLUT state folder in the sandbox, so the child
//! loads `cookbooks.json` at startup as a real `blut` does. Launches run in
//! that child with `BLUT_NO_CONTAIN=1` and need `python3`.
//!
//! The lowering golden is tests/fixtures/cookbooks/catalog/lowered.json, with
//! the sandbox's paths replaced by `<copy>`. Regenerate it with `cargo test
//! --test cookbook_catalog -- --ignored regenerate_golden`, and only for an
//! intended change.
#![cfg(unix)]

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use blut::cookbooks::install::{self, ManifestCookbook};
use blut::cookbooks::lower::{lower_for_check, lower_for_launch};
use blut::framework::cookbook::Registry;
use blut::framework::plan_spec::PlanSpec;
use serde_json::{Value, json};

const CHILD_ARGS_ENV: &str = "BLUT_COOKBOOK_CATALOG_TEST_CLI_ARGS";
const BEGIN: &str = "COOKBOOK-CATALOG-CLI-BEGIN";
const END: &str = "COOKBOOK-CATALOG-CLI-END";
const GOLDEN: &str = "tests/fixtures/cookbooks/catalog/lowered.json";

/// In-process cases change the process environment: one at a time.
static ENV_LOCK: Mutex<()> = Mutex::new(());

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), &target).unwrap();
        }
    }
}

fn python3() -> Option<PathBuf> {
    which::which("python3").ok()
}

// ── the sandbox ─────────────────────────────────────────────────────

struct Sandbox {
    dir: tempfile::TempDir,
}

struct Out {
    code: i32,
    stdout: String,
    stderr: String,
}

impl Out {
    fn ok(&self) -> &Self {
        assert_eq!(
            self.code, 0,
            "stdout:\n{}\nstderr:\n{}",
            self.stdout, self.stderr
        );
        self
    }

    fn failed(&self) -> &Self {
        assert_ne!(self.code, 0, "expected a failure; stdout:\n{}", self.stdout);
        self
    }
}

impl Sandbox {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        for sub in ["home", "jobs", "work", "src", "data"] {
            std::fs::create_dir_all(dir.path().join(sub)).unwrap();
        }
        Self { dir }
    }

    fn root(&self) -> &Path {
        self.dir.path()
    }

    /// A copy of fixture cookbook `name` at `<root>/src/<name>`.
    fn cookbook(&self, name: &str) -> PathBuf {
        let to = self.root().join("src").join(name);
        copy_dir(
            &repo().join("tests/fixtures/cookbooks/catalog").join(name),
            &to,
        );
        to
    }

    fn state_env(&self) -> Vec<(&'static str, OsString)> {
        let r = self.root();
        vec![
            ("HOME", r.join("home").into()),
            ("XDG_DATA_HOME", r.join("xdg-data").into()),
            ("XDG_CACHE_HOME", r.join("xdg-cache").into()),
            ("XDG_CONFIG_HOME", r.join("xdg-config").into()),
            ("XDG_STATE_HOME", r.join("xdg-state").into()),
            ("LAMU_TRAIN_DATA_DIR", r.join("data").into()),
            ("LAMU_TRAIN_JOBS_DIR", r.join("jobs").into()),
            ("LAMU_TRAIN_CACHE_DIR", r.join("global-cache").into()),
            ("BLUT_REGISTRY_DB", r.join("registry.db").into()),
            ("BLUT_EXP_STATE_DIR", r.join("exp-state").into()),
            ("BLUT_EXP_DIR", r.join("exp").into()),
            ("BLUT_ADMISSION_DIR", r.join("admission").into()),
            ("BLUT_BROKER_CONFIG", r.join("absent-broker.toml").into()),
            ("BLUT_CODE_DIR", r.join("code").into()),
            ("BLUT_COOKBOOKS_FILE", r.join("cookbooks.json").into()),
            ("BLUT_SYSTEMCTL", r.join("no-systemctl").into()),
            ("BLUT_SYSTEMD_RUN", r.join("no-systemd-run").into()),
            ("BLUT_NO_CONTAIN", "1".into()),
            ("BLUT_BOOT_ID", "cookbook-catalog-boot".into()),
        ]
    }

    /// Run the CLI in a child process, in `<root>/work`.
    fn cli(&self, args: &[&str]) -> Out {
        self.cli_with(args, &[])
    }

    fn cli_with(&self, args: &[&str], extra: &[(&str, OsString)]) -> Out {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", "cli_child", "--nocapture", "--test-threads=1"])
            .env(CHILD_ARGS_ENV, serde_json::to_string(args).unwrap())
            .current_dir(self.root().join("work"))
            .stdin(std::process::Stdio::null());
        for name in blut::schedule::ENVIRONMENT_ALLOWLIST {
            cmd.env_remove(name);
        }
        for (key, _) in std::env::vars_os() {
            if key.to_string_lossy().starts_with("BLUT_") && key.to_string_lossy() != CHILD_ARGS_ENV
            {
                cmd.env_remove(key);
            }
        }
        for (key, value) in self.state_env() {
            cmd.env(key, value);
        }
        for (key, value) in extra {
            cmd.env(key, value);
        }
        let out = cmd.output().unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let body = stdout
            .split_once(&format!("\n{BEGIN}\n"))
            .and_then(|(_, rest)| rest.split_once(&format!("{END}\n")))
            .map(|(body, _)| body.to_string())
            .unwrap_or_default();
        Out {
            code: out.status.code().unwrap_or(-1),
            stdout: body,
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    }

    fn jobs(&self) -> Vec<String> {
        let mut ids: Vec<String> = std::fs::read_dir(self.root().join("jobs"))
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .filter(|name| !name.starts_with('.'))
            .collect();
        ids.sort();
        ids
    }

    fn write(&self, rel: &str, body: &str) -> PathBuf {
        let path = self.root().join("work").join(rel);
        std::fs::write(&path, body).unwrap();
        path
    }
}

/// The child process: run the CLI with the arguments in `CHILD_ARGS_ENV`,
/// between two marker lines. A no-op in a normal test run.
#[test]
fn cli_child() {
    let Ok(args) = std::env::var(CHILD_ARGS_ENV) else {
        return;
    };
    let mut args: Vec<String> = serde_json::from_str(&args).unwrap();
    args.insert(0, "blut".to_string());
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    println!("\n{BEGIN}");
    let result = rt.block_on(blut::cli::run_from(Registry::new(), args));
    println!("{END}");
    if let Err(error) = result {
        eprintln!("child error: {error:#}");
        std::process::exit(blut::cli::exit_code_of(&error).max(1));
    }
}

// ── plans ───────────────────────────────────────────────────────────

/// The two-node plan of the fixture recipe, with inputs under `base`.
fn two_node_plan(base: &Path) -> Value {
    json!({
        "name": "tinyclf.fit_and_score",
        "nodes": [
            {"stage": "tinyclf.train", "args": {"shrink": 0.1, "in": {"data": {"path": base.join("samples/train.csv")}}}},
            {"stage": "tinyclf.score", "args": {"in": {"model": {"node": 0}, "data": {"path": base.join("samples/test.csv")}}}}
        ]
    })
}

fn spec(value: &Value) -> PlanSpec {
    serde_json::from_value(value.clone()).unwrap()
}

// ── install, list, show, update, remove ─────────────────────────────

/// A folder of shims that log each call, and a `git` that logs and runs the
/// real one.
fn shims(root: &Path) -> (PathBuf, PathBuf) {
    use std::os::unix::fs::PermissionsExt;
    let dir = root.join("shims");
    std::fs::create_dir_all(&dir).unwrap();
    let log = root.join("calls.log");
    let git = which::which("git").expect("git on PATH");
    let write = |name: &str, body: String| {
        let path = dir.join(name);
        std::fs::write(&path, body).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    };
    for name in [
        "python",
        "python3",
        "pip",
        "pip3",
        "uv",
        "cargo",
        "make",
        "env",
        "systemctl",
        "systemd-run",
    ] {
        write(
            name,
            format!(
                "#!/bin/sh\necho \"{name} $*\" >> '{}'\nexit 1\n",
                log.display()
            ),
        );
    }
    write(
        "git",
        format!(
            "#!/bin/sh\necho \"git $*\" >> '{}'\nexec '{}' \"$@\"\n",
            log.display(),
            git.display()
        ),
    );
    (dir, log)
}

fn git(dir: &Path, args: &[&str]) {
    let status = std::process::Command::new("git")
        .args([
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "-c",
            "core.hooksPath=/dev/null",
        ])
        .args(args)
        .current_dir(dir)
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .status()
        .unwrap();
    assert!(status.success(), "git {args:?}");
}

#[test]
fn add_list_show_update_and_remove_run_nothing_but_git() {
    use std::os::unix::fs::PermissionsExt;
    let sb = Sandbox::new();
    let src = sb.cookbook("tinyclf");
    let marker = sb.root().join("MARKER");
    // Programs of the folder that must not run: its interpreter, and a git
    // fsmonitor hook.
    std::fs::create_dir_all(src.join(".venv/bin")).unwrap();
    let planted = format!("#!/bin/sh\ntouch '{}'\n", marker.display());
    for program in [".venv/bin/python", "fsmonitor.sh"] {
        std::fs::write(src.join(program), &planted).unwrap();
        std::fs::set_permissions(src.join(program), std::fs::Permissions::from_mode(0o755))
            .unwrap();
    }
    std::fs::write(src.join(".gitignore"), ".venv/\n").unwrap();
    git(&src, &["init", "-q"]);
    git(&src, &["add", "-A"]);
    git(&src, &["commit", "-q", "-m", "tinyclf"]);
    git(
        &src,
        &[
            "config",
            "core.fsmonitor",
            &src.join("fsmonitor.sh").to_string_lossy(),
        ],
    );

    let (shim_dir, log) = shims(sb.root());
    let path: Vec<(&str, OsString)> = vec![("PATH", shim_dir.clone().into())];
    let src_text = src.to_string_lossy().into_owned();

    let added = sb.cli_with(
        &["cookbook", "add", &src_text, "--python", ".venv/bin/python"],
        &path,
    );
    added.ok();
    assert!(
        added.stdout.starts_with("pinned tinyclf "),
        "{}",
        added.stdout
    );
    assert!(
        added.stdout.contains("train, score, recipe fit_and_score")
            && added.stdout.contains("(nothing was run)"),
        "{}",
        added.stdout
    );

    let list = sb.cli_with(&["cookbook", "list"], &path);
    list.ok();
    assert!(list.stdout.contains("tinyclf"), "{}", list.stdout);
    assert!(list.stdout.contains("compiled in"), "{}", list.stdout);

    let show = sb.cli_with(&["cookbook", "show", "tinyclf"], &path);
    show.ok();
    assert!(
        show.stdout.contains("node        : tinyclf.train"),
        "{}",
        show.stdout
    );

    let node = sb.cli_with(&["cookbook", "show", "tinyclf.train"], &path);
    node.ok();
    assert!(
        node.stdout.contains("in          : data: tinyclf.table"),
        "{}",
        node.stdout
    );

    let shell = sb.cli_with(&["cookbook", "show", "tinyclf.train", "--shell"], &path);
    shell.ok();
    let expected = format!(
        "cd {} && PYTHONPATH=src .venv/bin/python -c ",
        src.display()
    );
    assert!(shell.stdout.starts_with(&expected), "{}", shell.stdout);
    assert!(
        shell.stdout.contains(
            r#"tinyclf:train '{"data":"samples/train.csv","model":"out/model","shrink":0.0}'"#
        ),
        "{}",
        shell.stdout
    );

    // `update` shows what changed, then pins the new copy.
    let manifest = src.join("blut-cookbook.toml");
    let text = std::fs::read_to_string(&manifest).unwrap().replace(
        "shrink = {",
        "steps = { type = \"int\", default = 3 }\nshrink = {",
    );
    std::fs::write(&manifest, text).unwrap();
    let updated = sb.cli_with(&["cookbook", "update", "tinyclf"], &path);
    updated.ok();
    assert!(
        updated.stdout.contains("node train: argument steps added"),
        "{}",
        updated.stdout
    );

    let removed = sb.cli_with(&["cookbook", "remove", "tinyclf"], &path);
    removed.ok();
    assert!(
        removed.stdout.contains("stays for the jobs"),
        "{}",
        removed.stdout
    );
    let list = sb.cli_with(&["cookbook", "list"], &path);
    assert!(!list.stdout.contains("tinyclf"), "{}", list.stdout);

    let calls = std::fs::read_to_string(&log).unwrap_or_default();
    let others: Vec<&str> = calls.lines().filter(|l| !l.starts_with("git ")).collect();
    assert!(others.is_empty(), "only git may run: {others:?}");
    assert!(
        calls.lines().any(|l| l.starts_with("git ")),
        "git listed the files"
    );
    assert!(!marker.exists(), "a program of the folder ran");
}

#[test]
fn an_installed_copy_does_not_follow_its_folder_and_a_broken_entry_only_warns() {
    let sb = Sandbox::new();
    let src = sb.cookbook("tinyclf");
    sb.cli(&["cookbook", "add", &src.to_string_lossy()]).ok();
    let manifest = src.join("blut-cookbook.toml");
    let text = std::fs::read_to_string(&manifest).unwrap().replace(
        "shrink = {",
        "steps = { type = \"int\", default = 3 }\nshrink = {",
    );
    std::fs::write(&manifest, text).unwrap();
    std::fs::remove_dir_all(src.join("recipes")).unwrap();

    let show = sb.cli(&["cookbook", "show", "tinyclf.train"]);
    show.ok();
    assert!(!show.stdout.contains("steps"), "{}", show.stdout);
    let list = sb.cli(&["recipe", "list"]);
    list.ok();
    assert!(
        list.stdout.contains("tinyclf.fit_and_score"),
        "{}",
        list.stdout
    );

    let updated = sb.cli(&["cookbook", "update", "tinyclf"]);
    updated.ok();
    let show = sb.cli(&["cookbook", "show", "tinyclf.train"]);
    assert!(
        show.stdout.contains("arg         : steps: int = 3"),
        "{}",
        show.stdout
    );
    let list = sb.cli(&["recipe", "list"]);
    assert!(
        !list.stdout.contains("tinyclf.fit_and_score"),
        "{}",
        list.stdout
    );

    // An entry whose copy is gone: a warning, and an error only where named.
    let file = sb.root().join("cookbooks.json");
    let mut installed: Value =
        serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
    installed["entries"].as_array_mut().unwrap().push(json!({
        "name": "ghost",
        "source": "/nowhere/ghost",
        "code": format!("sha256:{}", "0".repeat(64)),
        "manifest_sha256": "sha256:00",
        "installed_at": 1,
    }));
    std::fs::write(&file, installed.to_string()).unwrap();
    let help = sb.cli(&["exp", "--help"]);
    help.ok();
    assert!(
        help.stderr.contains("installed cookbook ghost"),
        "{}",
        help.stderr
    );
    let list = sb.cli(&["cookbook", "list"]);
    list.ok();
    assert!(
        list.stdout.contains("ghost") && list.stdout.contains("tinyclf"),
        "{}",
        list.stdout
    );
    let plan = sb.write(
        "ghost.json",
        &json!({"name": "g", "nodes": [{"stage": "ghost.train", "args": {}}]}).to_string(),
    );
    let check = sb.cli(&["plan", "check", &plan.to_string_lossy()]);
    check.failed();
    assert!(
        check.stderr.contains("could not be loaded"),
        "{}",
        check.stderr
    );

    // A file that does not parse: still a warning only.
    std::fs::write(&file, "{").unwrap();
    sb.cli(&["exp", "--help"]).ok();
}

// ── lowering ────────────────────────────────────────────────────────

/// Point the process's state folders into `root` while the guard lives.
struct EnvGuard {
    saved: Vec<(&'static str, Option<OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl EnvGuard {
    fn new(sb: &Sandbox) -> Self {
        let lock = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let mut saved = Vec::new();
        for (key, value) in sb.state_env() {
            saved.push((key, std::env::var_os(key)));
            // SAFETY: ENV_LOCK serializes every change of the environment in
            // this binary; the child-process cases do not read it.
            unsafe { std::env::set_var(key, value) };
        }
        Self { saved, _lock: lock }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..) {
            // SAFETY: as in `new`.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

/// `lowered` as JSON with the copy's folder written `<copy>`.
fn normalized(lowered: &PlanSpec, tree: &Path) -> String {
    serde_json::to_string_pretty(lowered)
        .unwrap()
        .replace(&tree.to_string_lossy().into_owned(), "<copy>")
        + "\n"
}

fn installed_registry(sb: &Sandbox) -> (Registry, ManifestCookbook) {
    let src = sb.cookbook("tinyclf");
    let added = install::add(&src, None, &[]).unwrap();
    let cookbook = ManifestCookbook::load(&added.entry).unwrap();
    let mut reg = Registry::new();
    blut::commands::register(&mut reg);
    reg.register_manifest(cookbook.clone());
    (reg, cookbook)
}

#[test]
fn a_two_node_plan_and_the_fixture_recipe_lower_to_the_golden() {
    let sb = Sandbox::new();
    let _env = EnvGuard::new(&sb);
    let (reg, cookbook) = installed_registry(&sb);
    let by_hand = lower_for_check(&spec(&two_node_plan(&cookbook.tree)), &reg).unwrap();
    let recipe = lower_for_check(&cookbook.recipe("fit_and_score").unwrap(), &reg).unwrap();
    let a = normalized(&by_hand, &cookbook.tree);
    let b = normalized(&recipe, &cookbook.tree);
    assert_eq!(a, b);
    let golden = std::fs::read_to_string(repo().join(GOLDEN)).unwrap();
    assert_eq!(a, golden, "regenerate with --ignored regenerate_golden");
    for node in &by_hand.nodes {
        assert_eq!(node.stage, "node");
    }
    assert_eq!(by_hand.edges, [(0, 1)]);
    // The lowered plan compiles; a plan without cookbook nodes is unchanged.
    by_hand.compile(&reg).unwrap();
    let plain = lower_for_check(&by_hand, &reg).unwrap();
    assert_eq!(normalized(&plain, &cookbook.tree), a);

    // Installing a cookbook moves no cache key: the code identity is the
    // same with and without it.
    let mut bare = Registry::new();
    blut::commands::register(&mut bare);
    assert_eq!(reg.code_identity(), bare.code_identity());
}

#[test]
#[ignore = "writes the golden; run only for an intended change"]
fn regenerate_golden() {
    let sb = Sandbox::new();
    let _env = EnvGuard::new(&sb);
    let (reg, cookbook) = installed_registry(&sb);
    let lowered = lower_for_check(&cookbook.recipe("fit_and_score").unwrap(), &reg).unwrap();
    std::fs::write(repo().join(GOLDEN), normalized(&lowered, &cookbook.tree)).unwrap();
}

#[test]
fn a_launch_pins_the_environment_and_the_inputs() {
    if python3().is_none() {
        eprintln!("skipped: python3 is not on PATH");
        return;
    }
    let sb = Sandbox::new();
    let _env = EnvGuard::new(&sb);
    let (reg, cookbook) = installed_registry(&sb);
    let lowered = lower_for_launch(&cookbook.recipe("fit_and_score").unwrap(), &reg).unwrap();
    let text = serde_json::to_string(&lowered).unwrap();
    assert!(!text.contains("unfrozen:"), "{text}");
    let train: Value = lowered.nodes[0].args.clone();
    assert!(train["env"].as_str().unwrap().starts_with("sha256:"));
    assert!(train["inputs"]["data"]["sha256"].as_str().unwrap().len() > 10);
}

#[test]
fn bad_wiring_fails_at_plan_check() {
    let sb = Sandbox::new();
    let src = sb.cookbook("tinyclf");
    sb.cli(&["cookbook", "add", &src.to_string_lossy()]).ok();
    let train = src.join("samples/train.csv");
    let test = src.join("samples/test.csv");
    let command =
        json!({"stage": "command", "args": {"node_id": "c", "argv": ["true"], "cwd": "/"}});
    let cases = [
        (
            "unknown port",
            json!({"name": "p", "nodes": [{"stage": "tinyclf.train", "args": {"in": {"data": {"path": train}, "rows": {"path": train}}}}]}),
            "has no input 'rows'",
        ),
        (
            "kind mismatch",
            json!({"name": "p", "nodes": [
                {"stage": "tinyclf.train", "args": {"in": {"data": {"path": train}}}},
                {"stage": "tinyclf.score", "args": {"in": {"model": {"node": 0}, "data": {"node": 0}}}}
            ]}),
            "takes kind 'tinyclf.table', but output 'model' of tinyclf.train is 'tinyclf.model'",
        ),
        (
            "missing input",
            json!({"name": "p", "nodes": [{"stage": "tinyclf.score", "args": {"in": {"data": {"path": test}}}}]}),
            "input model is not bound",
        ),
        (
            "ordinary edge",
            json!({"name": "p", "nodes": [
                {"stage": "tinyclf.train", "args": {"in": {"data": {"path": train}}}},
                {"stage": "tinyclf.score", "args": {"in": {"model": {"node": 0}, "data": {"path": test}}}}
            ], "edges": [[0, 1]]}),
            "Bind its input in `in` instead",
        ),
        (
            "mix with a compiled stage",
            json!({"name": "p", "nodes": [
                command,
                {"stage": "tinyclf.train", "args": {"in": {"data": {"node": 0}}}}
            ]}),
            "comes from node 0 (command), which is not a cookbook node",
        ),
    ];
    for (what, plan, message) in cases {
        let path = sb.write("bad.json", &plan.to_string());
        let out = sb.cli(&["plan", "check", &path.to_string_lossy()]);
        assert_ne!(out.code, 0, "{what}: accepted");
        assert!(out.stderr.contains(message), "{what}: {}", out.stderr);
    }
    // The good plan is accepted.
    let path = sb.write("good.json", &two_node_plan(&src).to_string());
    sb.cli(&["plan", "check", &path.to_string_lossy()]).ok();
}

#[test]
fn ssh_and_p2p_are_refused_before_anything_runs() {
    let sb = Sandbox::new();
    let src = sb.cookbook("tinyclf");
    sb.cli(&["cookbook", "add", &src.to_string_lossy()]).ok();
    let (shim_dir, log) = shims(sb.root());
    for launch in ["ssh:h1", "p2p"] {
        let mut plan = two_node_plan(&src);
        plan["nodes"][1]["launch"] = json!(launch);
        let path = sb.write("remote.json", &plan.to_string());
        let out = sb.cli_with(
            &["plan", "run", &path.to_string_lossy()],
            &[("PATH", shim_dir.clone().into())],
        );
        out.failed();
        assert!(
            out.stderr
                .contains("cookbook nodes run on this machine only in 0.4"),
            "{launch}: {}",
            out.stderr
        );
    }
    assert!(sb.jobs().is_empty(), "nothing was submitted");
    let calls = std::fs::read_to_string(&log).unwrap_or_default();
    assert!(calls.is_empty(), "nothing ran: {calls}");
}

#[test]
fn a_short_name_two_cookbooks_share_is_ambiguous() {
    let sb = Sandbox::new();
    for name in ["tinyclf", "other"] {
        let src = sb.cookbook(name);
        sb.cli(&["cookbook", "add", &src.to_string_lossy()]).ok();
    }
    let plan = sb.write(
        "train.json",
        &json!({"name": "p", "nodes": [{"stage": "train", "args": {}}]}).to_string(),
    );
    let out = sb.cli(&["plan", "check", &plan.to_string_lossy()]);
    out.failed();
    assert!(
        out.stderr.contains("other.train, tinyclf.train"),
        "{}",
        out.stderr
    );
    // A compiled stage's short name still resolves.
    let plan = sb.write(
        "command.json",
        &json!({"name": "p", "nodes": [{"stage": "command", "args": {"node_id": "c", "argv": ["true"], "cwd": "/"}}]})
            .to_string(),
    );
    sb.cli(&["plan", "check", &plan.to_string_lossy()]).ok();
    // A short name only one cookbook has resolves to it.
    let plan = sb.write(
        "score.json",
        &json!({"name": "p", "nodes": [{"stage": "score", "args": {"in": {"model": {"path": "m"}, "data": {"path": "d"}}}}]})
            .to_string(),
    );
    sb.cli(&["plan", "check", &plan.to_string_lossy()]).ok();
}

#[test]
fn the_registry_export_keeps_its_entries_and_adds_the_nodes() {
    let sb = Sandbox::new();
    let before = sb.cli(&["registry", "export", "--pretty"]);
    before.ok();
    for name in ["tinyclf", "other"] {
        let src = sb.cookbook(name);
        sb.cli(&["cookbook", "add", &src.to_string_lossy()]).ok();
    }
    let after = sb.cli(&["registry", "export", "--pretty"]);
    after.ok();
    let mut after: Value = serde_json::from_str(&after.stdout).unwrap();
    let stages = after["stages"].as_array_mut().unwrap();
    let nodes: Vec<Value> = stages
        .iter()
        .filter(|s| s.get("source").is_some())
        .cloned()
        .collect();
    let names: Vec<&str> = nodes.iter().map(|n| n["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["tinyclf.score", "other.train", "tinyclf.train"]);
    assert_eq!(nodes[0]["inputs"]["model"], "tinyclf.model");
    assert_eq!(nodes[0]["outputs"]["items"], "blut.items");
    stages.retain(|s| s.get("source").is_none());
    let before: Value = serde_json::from_str(&before.stdout).unwrap();
    assert_eq!(after, before, "the other entries are unchanged");
}

// ── the launch path ─────────────────────────────────────────────────

fn planspec(sb: &Sandbox, job: &str) -> String {
    std::fs::read_to_string(sb.root().join("jobs").join(job).join("planspec.json"))
        .unwrap_or_else(|e| panic!("planspec.json of {job}: {e}"))
}

fn assert_lowered(text: &str) {
    let spec: Value = serde_json::from_str(text).unwrap();
    for node in spec["nodes"].as_array().unwrap() {
        assert_eq!(node["stage"], "node", "{text}");
    }
    assert!(!text.contains("unfrozen:"), "{text}");
}

#[test]
fn plan_run_recipe_run_and_cookbook_run_keep_a_lowered_plan() {
    if python3().is_none() {
        eprintln!("skipped: python3 is not on PATH");
        return;
    }
    let sb = Sandbox::new();
    let src = sb.cookbook("tinyclf");
    sb.cli(&["cookbook", "add", &src.to_string_lossy()]).ok();

    let plan = sb.write("plan.json", &two_node_plan(&src).to_string());
    sb.cli(&["plan", "run", &plan.to_string_lossy()]).ok();
    let jobs = sb.jobs();
    assert_eq!(jobs.len(), 1, "{jobs:?}");
    assert_lowered(&planspec(&sb, &jobs[0]));

    sb.cli(&["recipe", "run", "tinyclf.fit_and_score"]).ok();
    let recipe_job = sb.jobs().into_iter().find(|j| !jobs.contains(j)).unwrap();
    assert_lowered(&planspec(&sb, &recipe_job));

    let data = src.join("samples/train.csv");
    let out = sb.cli(&[
        "cookbook",
        "run",
        "tinyclf.train",
        "--in",
        &format!("data={}", data.display()),
        "--set",
        "shrink=0.2",
    ]);
    out.ok();
    let all = sb.jobs();
    assert_eq!(all.len(), 3, "{all:?}");
    let run_job = all
        .iter()
        .find(|j| **j != jobs[0] && **j != recipe_job)
        .unwrap();
    let text = planspec(&sb, run_job);
    assert_lowered(&text);
    assert!(text.contains("\"shrink\": 0.2"), "{text}");

    // Neither cookbooks.json nor the folder is needed to resume.
    sb.cli(&["cookbook", "remove", "tinyclf"]).ok();
    std::fs::remove_dir_all(&src).unwrap();
    sb.cli(&["plan", "resume", &recipe_job]).ok();

    // `recipe declare --run` does not take the launch path: the stage says so.
    let src = sb.cookbook("tinyclf");
    sb.cli(&["cookbook", "add", &src.to_string_lossy()]).ok();
    let plan = sb.write("declared.json", &two_node_plan(&src).to_string());
    let out = sb.cli(&["recipe", "declare", &plan.to_string_lossy(), "--run"]);
    out.failed();
    assert!(
        out.stderr.contains("launch this with `blut plan run`"),
        "{}",
        out.stderr
    );
}

// ── check ───────────────────────────────────────────────────────────

#[test]
fn check_finds_a_blut_dependency_and_a_missing_function() {
    if python3().is_none() {
        eprintln!("skipped: python3 is not on PATH");
        return;
    }
    let sb = Sandbox::new();
    let src = sb.cookbook("tinyclf");
    let dir = src.to_string_lossy().into_owned();
    sb.cli(&["cookbook", "check", &dir]).ok();

    let pyproject = src.join("pyproject.toml");
    let text = std::fs::read_to_string(&pyproject).unwrap();
    std::fs::write(
        &pyproject,
        text.replace("dependencies = []", "dependencies = [\"blut-sdk>=0.1\"]"),
    )
    .unwrap();
    let out = sb.cli(&["cookbook", "check", &dir]);
    assert_eq!(out.code, 1, "{}{}", out.stdout, out.stderr);
    assert!(
        out.stdout
            .contains("pyproject.toml: the library depends on blut-sdk"),
        "{}",
        out.stdout
    );
    std::fs::write(&pyproject, text).unwrap();

    let manifest = src.join("blut-cookbook.toml");
    let text = std::fs::read_to_string(&manifest).unwrap();
    std::fs::write(&manifest, text.replace("tinyclf:score", "tinyclf:missing")).unwrap();
    let out = sb.cli(&["cookbook", "check", &dir, "--json"]);
    assert_eq!(out.code, 1, "{}{}", out.stdout, out.stderr);
    let report: Value = serde_json::from_str(&out.stdout).unwrap();
    let errors: Vec<&Value> = report["findings"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|f| f["level"] == "error")
        .collect();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(errors[0]["subject"], "score");
    assert!(
        errors[0]["message"]
            .as_str()
            .unwrap()
            .contains("has no top-level function missing"),
        "{errors:?}"
    );
}

#[test]
fn check_run_proves_the_standalone_rule() {
    if python3().is_none() {
        eprintln!("skipped: python3 is not on PATH");
        return;
    }
    let sb = Sandbox::new();
    let src = sb.cookbook("tinyclf");
    let dir = src.to_string_lossy().into_owned();
    let out = sb.cli(&["cookbook", "check", &dir, "--run"]);
    out.ok();
    assert!(
        out.stdout
            .contains("train        runs without BLUT and writes model"),
        "{}",
        out.stdout
    );
    assert!(
        out.stdout
            .contains("score        runs without BLUT and writes items"),
        "{}",
        out.stdout
    );

    // A node that needs a BLUT variable fails, although the variable is set
    // where the check runs.
    let init = src.join("src/tinyclf/__init__.py");
    let text = std::fs::read_to_string(&init).unwrap();
    std::fs::write(
        &init,
        text.replace(
            "    \"\"\"Fit the CSV file `data` and write the model to the file `model`.\"\"\"\n",
            "    \"\"\"Fit the CSV file `data` and write the model to the file `model`.\"\"\"\n    import os\n    os.environ[\"BLUT_PLANTED\"]\n",
        ),
    )
    .unwrap();
    let out = sb.cli_with(
        &["cookbook", "check", &dir, "--run"],
        &[("BLUT_PLANTED", "1".into())],
    );
    assert_eq!(out.code, 1, "{}{}", out.stdout, out.stderr);
    assert!(
        out.stdout.contains("train        failed without BLUT"),
        "{}",
        out.stdout
    );
    assert!(out.stdout.contains("BLUT_PLANTED"), "{}", out.stdout);
}
