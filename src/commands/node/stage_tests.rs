// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Tests of the node stages. They live beside the module because snapshots
//! are crate-private (src/lib.rs is frozen), so an integration test cannot
//! take one. Every test holds the crate's environment lock (through the
//! snapshot store's `Kit`), runs commands without containment
//! (`BLUT_NO_CONTAIN=1`) and keeps its state in a temporary folder.
#![cfg(unix)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use std::ffi::OsString;

use blut_types::cookbook::{
    DataPin, InstalledCookbook, InstalledCookbooks, ModelCode, NodeArgs, OutputDecl, SmokeSpec,
};
use serde_json::{Value, json};

use super::*;
use crate::framework::stage::{ErasedArtifact, StageDyn};
use crate::snapshot::code::{CodeRules, take};

/// Holds the crate's environment lock and points the snapshot store into a
/// temporary folder for the test's life (the snapshot tests' kit is private
/// to their module).
struct Kit {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Kit {
    fn new() -> Self {
        let lock = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let mut kit = Self {
            dir: tempfile::tempdir().unwrap(),
            saved: Vec::new(),
            _lock: lock,
        };
        let store = kit.path().join("store");
        kit.set("BLUT_CODE_DIR", Some(store.into_os_string()));
        kit
    }

    fn set(&mut self, key: &'static str, value: Option<OsString>) {
        self.saved.push((key, std::env::var_os(key)));
        // SAFETY: TEST_ENV_LOCK serializes every env mutation in the crate's
        // tests.
        unsafe {
            match value {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
    }

    fn path(&self) -> PathBuf {
        self.dir.path().canonicalize().unwrap()
    }

    fn folder(&self, name: &str) -> PathBuf {
        let dir = self.path().join(name);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }
}

impl Drop for Kit {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..).rev() {
            // SAFETY: as in `set`; the lock is still held.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
        // The store is read-only; make it removable.
        make_writable(self.dir.path());
    }
}

fn write(root: &Path, rel: &str, text: &str) -> PathBuf {
    let path = root.join(rel);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, text).unwrap();
    path
}

const FAKE_HELPER_SHA: &str =
    "sha256:0000000000000000000000000000000000000000000000000000000000000001";

fn no_helper(_: &str) -> Option<&'static str> {
    None
}

fn fake_helper(sha: &str) -> Option<&'static str> {
    (sha == FAKE_HELPER_SHA).then_some("print('the helper')\n")
}

/// The crate's environment lock, the snapshot store and every BLUT state
/// folder in a temporary folder, no containment, and variables a node must
/// not see unless it passes them.
struct Env {
    kit: Kit,
    jobs: u32,
}

impl Env {
    fn new() -> Self {
        let mut kit = Kit::new();
        let root = kit.path();
        for (key, value) in [
            ("BLUT_NO_CONTAIN", "1".into()),
            ("LAMU_TRAIN_DATA_DIR", root.join("data-dir")),
            ("BLUT_COOKBOOKS_FILE", root.join("cookbooks.json")),
            ("BLUT_EXP_STATE_DIR", root.join("exp-state")),
            ("MY_TOKEN", "secret".into()),
            ("BLUT_OUT_DIR", "/from/the/caller".into()),
            ("BLUT_SEED", "999".into()),
            ("CUDA_VISIBLE_DEVICES", "0".into()),
        ] {
            kit.set(key, Some(value.into_os_string()));
        }
        Self { kit, jobs: 0 }
    }

    fn root(&self) -> PathBuf {
        self.kit.path()
    }

    /// A context for one attempt in a new job directory.
    fn ctx(&mut self, attempt: u32) -> StageContext {
        self.jobs += 1;
        let job = self.root().join(format!("job-{}", self.jobs));
        std::fs::create_dir_all(&job).unwrap();
        let mut ctx = StageContext::for_test(job.clone(), job.join("stages/0-node"));
        ctx.attempt = attempt;
        ctx
    }

    /// Record `name` as installed from `source`, so relative data is found.
    fn install(&self, name: &str, source: &Path, code: &str) {
        let list = InstalledCookbooks::new(vec![InstalledCookbook::new(
            name,
            source.display().to_string(),
            code,
            "sha256:manifest",
            0,
        )]);
        std::fs::write(
            self.root().join("cookbooks.json"),
            serde_json::to_vec(&list).unwrap(),
        )
        .unwrap();
    }
}

async fn run(ctx: &StageContext, args: &NodeArgs) -> Result<NodeOutput, StageError> {
    run_with(ctx, args, no_helper).await
}

async fn run_with(
    ctx: &StageContext,
    args: &NodeArgs,
    helper: HelperSource,
) -> Result<NodeOutput, StageError> {
    run_node(ctx, &Upstream::default(), args, NODE_STAGE, false, helper).await
}

/// `root` with every path of the run's temporary folder replaced by `<T>`.
fn scrub(text: &str, root: &Path) -> String {
    text.replace(&root.display().to_string(), "<T>")
}

fn outputs(pairs: &[(&str, OutputDecl)]) -> BTreeMap<String, OutputDecl> {
    pairs
        .iter()
        .map(|(name, decl)| (name.to_string(), decl.clone()))
        .collect()
}

fn args_of(value: Value) -> serde_json::Map<String, Value> {
    value.as_object().unwrap().clone()
}

const MANIFEST: &str = r#"schema = "blut.cookbook/v0.1"
name = "tinyclf"

[[node]]
id = "train"
run = ["python3", "train.py", "{args}", "--seed", "{seed}", "--out", "{out.model}"]
[node.args]
lr = 0.001
steps = 3
amp = { type = "bool", default = true, off = "--no-amp" }
tags = { type = "list", default = [] }
[node.out]
model = "tinyclf.model"

[[node]]
id = "shell"
run = ["sh", "run.sh", "{args.name}", "{out}"]
data = ["data/table.csv"]
[node.args]
name = "x"
[node.out]
result = { kind = "tinyclf.table", path = "." }
"#;

const TRAIN_PY: &str = r#"import json, os, sys
out = sys.argv[sys.argv.index("--out") + 1]
keys = ["BLUT_OUT_DIR", "BLUT_SEED", "BLUT_SMOKE", "CUDA_VISIBLE_DEVICES", "MY_TOKEN",
        "PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "VIRTUAL_ENV"]
with open(out, "w") as handle:
    json.dump({"argv": sys.argv[1:], "cwd": os.getcwd(),
               "env": {k: os.environ.get(k) for k in keys}}, handle, sort_keys=True)
"#;

const RUN_SH: &str = r#"cat data/table.csv > "$2/copy.csv"
printf '%s\n%s\n%s\n' "$1" "$(pwd)" "${CUDA_VISIBLE_DEVICES-unset}" > "$2/seen.txt"
"#;

/// The tinyclf cookbook: a folder, its code snapshot (data left out) and
/// its data pin. It is installed, so its relative data is found.
fn tinyclf(env: &Env) -> (PathBuf, String, DataPin) {
    let dir = env.kit.folder("tinyclf");
    write(&dir, "blut-cookbook.toml", MANIFEST);
    write(&dir, "train.py", TRAIN_PY);
    write(&dir, "run.sh", RUN_SH);
    write(&dir, "data/table.csv", "a,b\n1,2\n");
    let rules = CodeRules {
        exclude: vec!["data/table.csv".into()],
        ..CodeRules::default()
    };
    let snapshot = take(&dir, &rules).unwrap();
    let pin = crate::snapshot::data::pin(&dir, "data/table.csv").unwrap();
    env.install("tinyclf", &dir, &snapshot.id);
    (dir, snapshot.id, pin)
}

fn train_args(code: &str) -> NodeArgs {
    NodeArgs::new("tinyclf.train", code)
        .with_run(
            [
                "python3",
                "train.py",
                "{args}",
                "--seed",
                "{seed}",
                "--out",
                "{out.model}",
            ]
            .map(String::from)
            .to_vec(),
        )
        .with_args(args_of(
            json!({"lr": 0.01, "steps": 3, "amp": false, "tags": ["a", "b"]}),
        ))
        .with_seed(Some(7))
        .with_outputs(outputs(&[("model", OutputDecl::new("tinyclf.model"))]))
        .with_env_pass(vec![
            "MY_TOKEN".into(),
            "BLUT_OUT_DIR".into(),
            "BLUT_SEED".into(),
        ])
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn a_python_node_gets_the_command_line_folder_and_environment_it_declares() {
    let mut env = Env::new();
    let (_, code, _) = tinyclf(&env);
    let ctx = env.ctx(1);
    let out = run(&ctx, &train_args(&code)).await.unwrap();
    let seen = scrub(&read_json(&out.path.join("model")).to_string(), &env.root());
    assert_eq!(
        seen,
        json!({
            "argv": ["--no-amp", "--lr", "0.01", "--steps", "3", "--tags", "a", "b",
                     "--seed", "7", "--out", "<T>/job-1/stages/0-node/out/model"],
            "cwd": "<T>/job-1/stages/0-node/work",
            "env": {
                "BLUT_OUT_DIR": "<T>/job-1/stages/0-node/out",
                "BLUT_SEED": "7",
                "BLUT_SMOKE": null,
                "CUDA_VISIBLE_DEVICES": "",
                "MY_TOKEN": "secret",
                "PYTHONPATH": null,
                "PYTHONDONTWRITEBYTECODE": null,
                "VIRTUAL_ENV": null,
            },
        })
        .to_string(),
        "argv, cwd and env; BLUT_* engine keys win over env_pass; no GPU for the CPU stage"
    );
    // The output describes itself, and the copy is gone.
    let described = read_json(&out.path.join("blut-node.json"));
    assert_eq!(
        described,
        json!({
            "schema": "blut.node-output/v1",
            "node": "tinyclf.train",
            "code": code,
            "primary": "model",
            "outputs": {"model": {"kind": "tinyclf.model", "path": "model"}},
        })
    );
    assert!(!ctx.stage_dir.join("work").exists());
    assert_eq!(out.content_hash, ContentHash::hash_dir(&out.path).unwrap());
}

#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn a_sh_node_reads_its_linked_data_and_writes_its_whole_output_directory() {
    let mut env = Env::new();
    let (_, code, pin) = tinyclf(&env);
    let args = NodeArgs::new("tinyclf.shell", &code)
        .with_run(
            ["sh", "run.sh", "{args.name}", "{out}"]
                .map(String::from)
                .to_vec(),
        )
        .with_args(args_of(json!({"name": "hello world"})))
        .with_data(vec![pin])
        .with_outputs(outputs(&[(
            "result",
            OutputDecl::new("tinyclf.table").with_path(Some(".".into())),
        )]));
    let ctx = env.ctx(1);
    let out = run(&ctx, &args).await.unwrap();
    assert_eq!(
        std::fs::read_to_string(out.path.join("copy.csv")).unwrap(),
        "a,b\n1,2\n"
    );
    assert_eq!(
        scrub(
            &std::fs::read_to_string(out.path.join("seen.txt")).unwrap(),
            &env.root()
        ),
        "hello world\n<T>/job-1/stages/0-node/work\n\n"
    );
    assert_eq!(out.port_path(None).unwrap().0, out.path);
}

/// A virtual environment without pip, with fixture packages.
struct Venv {
    dir: PathBuf,
    python: PathBuf,
    site: PathBuf,
}

fn venv(at: &Path) -> Venv {
    let made = Command::new("python3")
        .args(["-m", "venv", "--without-pip"])
        .arg(at)
        .output()
        .unwrap();
    assert!(
        made.status.success(),
        "{}",
        String::from_utf8_lossy(&made.stderr)
    );
    let python = at.join("bin/python");
    let out = Command::new(&python)
        .args([
            "-I",
            "-c",
            "import sysconfig; print(sysconfig.get_paths()['purelib'])",
        ])
        .output()
        .unwrap();
    let site = PathBuf::from(String::from_utf8(out.stdout).unwrap().trim());
    Venv {
        dir: at.to_path_buf(),
        python,
        site,
    }
}

impl Venv {
    /// Install the fixture package `name` at `version` (metadata only).
    fn package(&self, name: &str, version: &str) {
        let info = self.site.join(format!("{name}-{version}.dist-info"));
        for entry in std::fs::read_dir(&self.site).unwrap().flatten() {
            let file = entry.file_name().to_string_lossy().into_owned();
            if file.starts_with(&format!("{name}-")) && file.ends_with(".dist-info") {
                std::fs::remove_dir_all(entry.path()).unwrap();
            }
        }
        write(
            &info,
            "METADATA",
            &format!("Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"),
        );
        let base = format!("{name}-{version}.dist-info");
        write(
            &info,
            "RECORD",
            &format!("{base}/METADATA,,\n{base}/RECORD,,\n"),
        );
    }
}

const LIB_PY: &str = r#"import json, os, sys

def fit(lr, flag, model):
    with open(model, "w") as handle:
        json.dump({"lr": lr, "flag": flag, "python": sys.executable,
                   "path": os.environ.get("PYTHONPATH"),
                   "venv": os.environ.get("VIRTUAL_ENV"),
                   "bytecode": os.environ.get("PYTHONDONTWRITEBYTECODE"),
                   "unbuffered": os.environ.get("PYTHONUNBUFFERED")}, handle, sort_keys=True)
"#;

/// A Python project with its own environment: its folder, code snapshot,
/// environment id and the venv.
fn python_project(env: &Env) -> (PathBuf, String, String, Venv) {
    let dir = env.kit.folder("proj");
    write(&dir, "proj_lib.py", LIB_PY);
    write(&dir, "data/train.txt", "rows\n");
    let venv = venv(&env.root().join("venv"));
    venv.package("fixturepkg", "1.0");
    let snapshot = take(
        &dir,
        &CodeRules {
            exclude: vec!["data/train.txt".into()],
            ..CodeRules::default()
        },
    )
    .unwrap();
    let probed = crate::snapshot::env::probe(&venv.python, &dir, &[]).unwrap();
    (dir, snapshot.id, probed.id, venv)
}

fn call_args(code: &str, env_id: &str) -> NodeArgs {
    NodeArgs::new("proj.fit", code)
        .with_call(Some("proj_lib:fit".into()))
        .with_env(Some(env_id.into()))
        .with_pythonpath(vec![".".into()])
        .with_args(args_of(json!({"lr": 0.5, "flag": true})))
        .with_outputs(outputs(&[("model", OutputDecl::new("proj.model"))]))
}

#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn a_call_node_runs_in_its_environment_with_its_import_folders() {
    let mut env = Env::new();
    let (_, code, env_id, venv) = python_project(&env);
    let ctx = env.ctx(1);
    let out = run(&ctx, &call_args(&code, &env_id)).await.unwrap();
    let seen = read_json(&out.path.join("model"));
    let root = env.root();
    assert_eq!(
        scrub(&seen.to_string(), &root),
        json!({
            "lr": 0.5,
            "flag": true,
            "python": scrub(&venv.python.display().to_string(), &root),
            "path": "<T>/job-1/stages/0-node/work",
            "venv": scrub(&venv.dir.display().to_string(), &root),
            "bytecode": "1",
            "unbuffered": "1",
        })
        .to_string()
    );
}

#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn edits_after_lowering_change_nothing_or_stop_the_run_before_it_starts() {
    let mut env = Env::new();
    let (dir, code, env_id, venv) = python_project(&env);
    env.install("proj", &dir, &code);
    let pin = crate::snapshot::data::pin(&dir, "data/train.txt").unwrap();
    let args = call_args(&code, &env_id).with_data(vec![pin]);

    // The code edit changes nothing: the copy is the snapshot's.
    write(
        &dir,
        "proj_lib.py",
        "def fit(**kw):\n    raise SystemExit(9)\n",
    );
    let ctx = env.ctx(1);
    run(&ctx, &args)
        .await
        .expect("the snapshot runs, not the edit");

    // A new package runs, with one warning.
    venv.package("extrapkg", "0.1");
    let ctx = env.ctx(1);
    let prepared = prepare(
        &ctx.stage_dir,
        "default",
        &args,
        &BTreeMap::new(),
        false,
        no_helper,
    )
    .map_err(|e| e.to_string())
    .unwrap();
    assert_eq!(prepared.warnings.len(), 1, "{:?}", prepared.warnings);
    assert!(prepared.warnings[0].contains("extrapkg 0.1"));
    run(&ctx, &args).await.expect("an added package runs");

    // A changed package stops a training node before its program starts.
    venv.package("fixturepkg", "2.0");
    let ctx = env.ctx(1);
    let err = run(&ctx, &args).await.unwrap_err().to_string();
    assert!(err.contains("fixturepkg 1.0 -> 2.0"), "{err}");
    assert!(!ctx.job_dir.join("logs").exists(), "nothing was started");
    // For a scoring node it is a warning.
    let scoring = args
        .clone()
        .with_model(Some(ModelCode::new(&code, "proj_lib.py:fit")));
    let ctx = env.ctx(1);
    let prepared = prepare(
        &ctx.stage_dir,
        "default",
        &scoring,
        &BTreeMap::new(),
        false,
        no_helper,
    )
    .map_err(|e| e.to_string())
    .unwrap();
    assert!(
        prepared
            .warnings
            .iter()
            .any(|w| w.contains("fixturepkg 1.0 -> 2.0")),
        "{:?}",
        prepared.warnings
    );
    venv.package("fixturepkg", "1.0");

    // The data edit stops it too, naming the file.
    write(&dir, "data/train.txt", "other rows\n");
    let ctx = env.ctx(1);
    let err = run(&ctx, &args).await.unwrap_err().to_string();
    assert!(err.contains("data/train.txt changed"), "{err}");
    assert!(!ctx.job_dir.join("logs").exists(), "nothing was started");
}

#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn a_scoring_node_sees_the_helper_and_the_model_code_and_an_unknown_helper_fails_closed() {
    let mut env = Env::new();
    let suite = env.kit.folder("suite");
    write(
        &suite,
        "score.sh",
        "cat \"$1\" > \"$3/items.jsonl\"; ls \"$2\" >> \"$3/items.jsonl\"\n",
    );
    let suite_code = take(&suite, &CodeRules::default()).unwrap().id;
    let arm = env.kit.folder("arm");
    write(&arm, "train_v2.py", "def load_model(path): pass\n");
    let arm_code = take(&arm, &CodeRules::default()).unwrap().id;
    let args = NodeArgs::new("exp-digits.score", &suite_code)
        .with_run(
            ["sh", "score.sh", "{helper}", "{model_code}", "{out}"]
                .map(String::from)
                .to_vec(),
        )
        .with_helper(Some(FAKE_HELPER_SHA.into()))
        .with_model(Some(ModelCode::new(&arm_code, "train_v2.py:load_model")))
        .with_outputs(outputs(&[(
            "items",
            OutputDecl::new("blut.items").with_path(Some("items.jsonl".into())),
        )]));
    let ctx = env.ctx(1);
    let out = run_with(&ctx, &args, fake_helper).await.unwrap();
    assert_eq!(
        std::fs::read_to_string(out.path.join("items.jsonl")).unwrap(),
        "print('the helper')\ntrain_v2.py\n"
    );
    assert!(!ctx.stage_dir.join("model_code").exists());
    assert!(!wants_checkpoint(&args), "a scoring node gets no slot");

    let ctx = env.ctx(1);
    let err = run(&ctx, &args).await.unwrap_err().to_string();
    assert!(
        err.contains(FAKE_HELPER_SHA) && err.contains("another build"),
        "{err}"
    );
}

fn sh_node(code: &str, script_args: &[&str], outs: &[(&str, OutputDecl)]) -> NodeArgs {
    let mut run = vec!["sh".to_string(), "prog.sh".to_string()];
    run.extend(script_args.iter().map(|a| a.to_string()));
    NodeArgs::new("shop.prog", code)
        .with_run(run)
        .with_outputs(outputs(outs))
}

fn sh_project(env: &Env, name: &str, script: &str) -> String {
    let dir = env.kit.folder(name);
    write(&dir, "prog.sh", script);
    take(&dir, &CodeRules::default()).unwrap().id
}

#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn the_output_contract_names_what_is_missing_and_where_the_program_wrote() {
    let mut env = Env::new();
    let code = sh_project(&env, "p1", "echo weights > model.bin\nexit \"$1\"\n");
    let model = OutputDecl::new("shop.model");

    let ctx = env.ctx(1);
    let err = run(&ctx, &sh_node(&code, &["0"], &[("model", model.clone())]))
        .await
        .unwrap_err();
    let text = err.to_string();
    assert!(
        matches!(err, StageError::BadInput(_)),
        "never retried: {err:?}"
    );
    assert!(
        text.contains("did not write output 'model'") && text.contains("it wrote model.bin"),
        "{text}"
    );

    let with_from = model.clone().with_from(Some("model.bin".into()));
    let ctx = env.ctx(1);
    let out = run(
        &ctx,
        &sh_node(&code, &["0"], &[("model", with_from.clone())]),
    )
    .await
    .unwrap();
    assert_eq!(
        std::fs::read_to_string(out.path.join("model")).unwrap(),
        "weights\n"
    );

    let ctx = env.ctx(1);
    let err = run(
        &ctx,
        &sh_node(&code, &["3"], &[("model", with_from.clone())]),
    )
    .await
    .unwrap_err();
    assert_eq!(exit_code(&err), Some(3), "{err:?}");

    let ctx = env.ctx(1);
    let err = run(
        &ctx,
        &sh_node(
            &code,
            &["0"],
            &[("model", with_from), ("log", OutputDecl::new("shop.log"))],
        ),
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(err.contains("did not write output 'log'"), "{err}");

    // A link out of the output directory is refused.
    let code = sh_project(&env, "p2", "ln -s /etc/hostname \"$1/model\"\n");
    let ctx = env.ctx(1);
    let err = run(
        &ctx,
        &sh_node(&code, &["{out}"], &[("model", OutputDecl::new("k"))]),
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(err.contains("outside the output directory"), "{err}");
}

#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn a_placeholder_id_and_a_deleted_snapshot_are_refused_before_anything_runs() {
    let mut env = Env::new();
    let ctx = env.ctx(1);
    let args = sh_node("unfrozen:code", &[], &[("m", OutputDecl::new("k"))]);
    let err = run(&ctx, &args).await.unwrap_err().to_string();
    assert!(err.contains("blut plan run"), "{err}");

    let missing = format!("sha256:{}", "ab".repeat(32));
    let ctx = env.ctx(1);
    let err = run(
        &ctx,
        &sh_node(&missing, &[], &[("m", OutputDecl::new("k"))]),
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(err.contains("is not on this machine"), "{err}");
    assert!(!ctx.job_dir.join("logs").exists());
}

#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn only_a_python_smoke_run_gets_the_watch_folder() {
    let mut env = Env::new();
    let (_, code, env_id, _venv) = python_project(&env);
    let real = call_args(&code, &env_id);
    let ctx = env.ctx(1);
    let prepared = prepare(
        &ctx.stage_dir,
        "default",
        &real,
        &BTreeMap::new(),
        false,
        no_helper,
    )
    .map_err(|e| e.to_string())
    .unwrap();
    let path = &prepared.spec.env["PYTHONPATH"];
    assert!(!path.contains("watch"), "{path}");
    assert!(!prepared.spec.env.contains_key(ENV_OPENS));
    assert!(prepared.spec.checkpoint);

    let smoke = real.clone().with_smoke(Some(SmokeSpec::new(60)));
    let ctx = env.ctx(1);
    let prepared = prepare(
        &ctx.stage_dir,
        "default",
        &smoke,
        &BTreeMap::new(),
        false,
        no_helper,
    )
    .map_err(|e| e.to_string())
    .unwrap();
    let watch = ctx.stage_dir.join("watch");
    assert!(
        prepared.spec.env["PYTHONPATH"].starts_with(&watch.display().to_string()),
        "{:?}",
        prepared.spec.env
    );
    assert_eq!(
        std::fs::read_to_string(watch.join("sitecustomize.py")).unwrap(),
        WATCH_OPENS
    );
    assert_eq!(
        prepared.spec.env[ENV_OPENS],
        ctx.stage_dir.join(OPENS_FILE).display().to_string()
    );
    assert_eq!(prepared.spec.env[ENV_SMOKE], "1");
    assert!(!prepared.spec.checkpoint, "a smoke run gets no slot");
    assert_eq!(label(&smoke), "proj.fit (preflight)");
    assert!(!NodeStage.cacheable(&smoke) && NodeStage.cacheable(&real));

    // And the smoke run lists what it read.
    let out = run(&ctx, &smoke).await.unwrap();
    assert!(out.path.join("model").is_file());
    let opens = std::fs::read(ctx.stage_dir.join(OPENS_FILE)).unwrap();
    let opens = String::from_utf8_lossy(&opens);
    assert!(opens.contains("proj_lib.py"), "{opens}");
}

#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn equal_bytes_give_one_content_id_and_a_large_output_is_captured_and_restored() {
    use crate::framework::artifact_store::{ArtifactRole, capture, restore};
    let mut env = Env::new();
    let code = sh_project(
        &env,
        "big",
        "echo same > \"$1/a\"\nif [ \"$2\" = big ]; then truncate -s 300M \"$1/b\"; fi\n",
    );
    let args = |size: &str| {
        sh_node(
            &code,
            &["{out}", size],
            &[("m", OutputDecl::new("k").with_path(Some(".".into())))],
        )
    };
    let stage: &dyn StageDyn = &NodeStage;
    let mut ids = Vec::new();
    for attempt in [1, 2] {
        let ctx = env.ctx(attempt);
        let out = run(&ctx, &args("small")).await.unwrap();
        let stored = capture(
            stage,
            ErasedArtifact::from_typed(&out).unwrap(),
            &ctx.stage_dir,
            ArtifactRole::Output,
            None,
        )
        .unwrap();
        ids.push(stored.manifest.content_id);
    }
    assert_eq!(ids[0], ids[1], "two jobs and two attempts, one id");

    let ctx = env.ctx(1);
    let out = run(&ctx, &args("big")).await.unwrap();
    let stored = capture(
        stage,
        ErasedArtifact::from_typed(&out).unwrap(),
        &ctx.stage_dir,
        ArtifactRole::Output,
        None,
    )
    .unwrap();
    assert_ne!(stored.manifest.content_id, ids[0]);
    let into = env.root().join("restored");
    std::fs::create_dir_all(&into).unwrap();
    let back: NodeOutput = restore(stage, &stored, &into, ArtifactRole::Output, None)
        .unwrap()
        .into_typed()
        .unwrap();
    assert_eq!(
        std::fs::metadata(back.path.join("b")).unwrap().len(),
        300 << 20
    );
    assert_eq!(back.content_hash, out.content_hash);
}

#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn a_failed_training_attempt_resumes_from_its_checkpoint() {
    use crate::framework::executor::{ExecCtx, ParallelExecutor};
    use crate::framework::retry::{Backoff, RetryOn, RetryPolicy};
    let env = Env::new();
    let script = r#"if [ "$BLUT_RESUME" = 1 ]; then
  printf '%s\n' "$BLUT_CHECKPOINT_DIR" > "$BLUT_OUT_DIR/resumed"
  cat "$BLUT_CHECKPOINT_DIR/ckpt" >> "$BLUT_OUT_DIR/resumed"
  exit 0
fi
echo step5 > "$BLUT_CHECKPOINT_DIR/ckpt"
printf '{"status":"running","attempt_id":"%s","step":5,"pid":%s,"heartbeat_unix":%s}' \
  "$BLUT_ATTEMPT_ID" "$$" "$(date +%s)" > "$BLUT_CHECKPOINT_DIR/state.json"
printf '%s\n' "$BLUT_CHECKPOINT_DIR" > "$1"
exit 3
"#;
    let code = sh_project(&env, "ckpt", script);
    let first = env.root().join("first-dir");
    let args = sh_node(
        &code,
        &[first.to_str().unwrap()],
        &[(
            "log",
            OutputDecl::new("k").with_path(Some("resumed".into())),
        )],
    );
    let mut plan = super::super::recipe::compile(serde_json::to_value(&args).unwrap()).unwrap();
    plan.nodes[0].retry = Some(RetryPolicy {
        max_attempts: 2,
        backoff: Backoff::None,
        retry_on: RetryOn::Transient,
    });
    let job = env.root().join("jobs/ckpt");
    std::fs::create_dir_all(&job).unwrap();
    let ctx = ExecCtx::new(job.clone()).with_checkpoint_root(env.root().join("checkpoints"));
    tokio::time::timeout(
        std::time::Duration::from_secs(120),
        ParallelExecutor::execute(plan, ctx),
    )
    .await
    .expect("the plan hung")
    .expect("the retry succeeds");
    let first_dir = std::fs::read_to_string(&first).unwrap();
    let resumed = std::fs::read_to_string(job.join("stages/0-node/out/resumed")).unwrap();
    assert_eq!(resumed, format!("{first_dir}step5\n"));
}

#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn restricted_data_stays_here_and_an_ssh_launch_is_refused() {
    use crate::broker::placement::{HoldWait, NodeSite, PlacementStop, place_node};
    use blut_types::admission::{NodeLaunch, QueueClass};
    let _env = Env::new();
    let args = sh_node("sha256:x", &[], &[]);
    assert_eq!(
        NodeStage.placement(&args).remote_class(),
        None,
        "p2p keeps it here"
    );
    assert_eq!(NodeGpuStage.placement(&args).remote_class(), None);

    let stage: std::sync::Arc<dyn StageDyn> = std::sync::Arc::new(NodeStage);
    let value = serde_json::to_value(&args).unwrap();
    let input = ErasedArtifact::from_typed(&Upstream::default()).unwrap();
    let (hub, _rx) = crate::framework::status::StatusHub::new();
    let cancel = tokio_util::sync::CancellationToken::new();
    let wait = HoldWait {
        node_idx: 0,
        stage_name: NODE_STAGE,
        status: &hub,
        cancel: &cancel,
        deadline: None,
        admission_wait: Some(std::time::Duration::ZERO),
        poll: std::time::Duration::from_millis(10),
    };
    let job_dir = PathBuf::from("/nonexistent-job");
    let tenant = crate::tenant::Tenant::default();
    let place = |launch: NodeLaunch| {
        let site = NodeSite {
            launch: Box::leak(Box::new(launch)),
            job_id: "job",
            job_dir: &job_dir,
            node_idx: 0,
            stage: &stage,
            args: &value,
            input: &input,
            needs: None,
            class: QueueClass::Interactive,
            timeout: crate::framework::retry::StageTimeout::NONE,
            pinned: None,
            tenant: &tenant,
            custody: blut_types::trust::DataClass::Internal,
        };
        place_node(site, None, None, &wait)
    };
    assert!(
        matches!(place(NodeLaunch::Auto).await, Ok(None)),
        "auto stays here"
    );
    match place(NodeLaunch::ssh(vec!["gpu-box".into()])).await {
        Err(PlacementStop::Refused(why)) => {
            assert!(why.contains("restricted data"), "{why}");
        }
        other => panic!("an ssh launch must be refused: {other:?}"),
    }
}

/// G12: a node that leaves out an argument its declaration gives a default
/// is handed that default on its command line (`{args}`), read from the
/// code snapshot's `blut-cookbook.toml` (or an arm's recorded declaration)
/// as the stage starts. Cookbook lowering writes defaults into the node's
/// args, but a hand-written plan need not, and neither source is a launch
/// input: the default was never judged, and a job reading a clinical
/// folder through it ran Open. The defaults the node is handed are judged
/// before the command starts, and one not Open tightens the job.
#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn a_default_the_declaration_fills_in_is_judged_before_the_command_starts() {
    let mut env = Env::new();
    let dir = env.kit.folder("g12");
    write(
        &dir,
        "blut-cookbook.toml",
        r#"schema = "blut.cookbook/v0.1"
name = "g12"

[[node]]
id = "train"
run = ["sh", "run.sh", "{out}", "{args}"]
[node.args]
data = "/g12-ward/rec.edf"
lr = 0.5
[node.out]
result = { kind = "g12.result", path = "." }
"#,
    );
    write(&dir, "run.sh", "echo ok > \"$1/done.txt\"\n");
    let code = take(&dir, &CodeRules::default()).unwrap().id;
    env.install("g12", &dir, &code);
    let args = NodeArgs::new("g12.train", &code)
        .with_run(
            ["sh", "run.sh", "{out}", "{args}"]
                .map(String::from)
                .to_vec(),
        )
        .with_args(args_of(json!({ "lr": 0.5 })))
        .with_outputs(outputs(&[(
            "result",
            OutputDecl::new("g12.result").with_path(Some(".".into())),
        )]));
    let judge = crate::custody::gate::testing::RuleJudge::new();
    judge.restrict("/g12-ward");
    let mut ctx = env.ctx(1);
    let run = crate::custody::gate::testing::open_run(judge.clone(), &env.root(), "job-1");
    ctx.custody = crate::framework::stage::LaunchCustody::recorded(run.clone());
    assert!(run.is_open());
    run_with(&ctx, &args, no_helper)
        .await
        .expect("the node runs, Restricted");
    assert!(
        ctx.stage_dir.join("out/done.txt").is_file(),
        "the command ran"
    );
    assert!(!run.is_open(), "the default named a clinical folder");
    let log = crate::custody::record::read_log(&env.root().join("job-1")).unwrap();
    assert!(
        log.iter().any(|entry| matches!(
            entry,
            crate::custody::LogEntry::Tightened {
                cause: crate::custody::Cause::Node { node },
                ..
            } if node == "g12.train"
        )),
        "{log:?}"
    );
    assert!(
        judge
            .judged()
            .iter()
            .any(|(_, value)| value.to_string().contains("/g12-ward/rec.edf")),
        "the default was judged"
    );

    // A stage another host sent here (a cloud worker's) runs under the
    // class it was given, with no record here to tighten: a default not
    // Open by this host's stores refuses it before the command starts.
    let _judged = crate::custody::gate::judge_launches_by(judge.clone());
    let given = env.ctx(1);
    assert!(given.custody.run().is_none());
    let refused = run_with(&given, &args, no_helper)
        .await
        .expect_err("a default not Open here refuses the node");
    assert!(
        refused
            .to_string()
            .contains("not Open by this host's stores"),
        "{refused}"
    );
    assert!(
        !given.stage_dir.join("out/done.txt").exists(),
        "the command did not run"
    );
}
