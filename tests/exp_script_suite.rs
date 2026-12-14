// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! A suite that is a scoring function in the project (SA-score): what its
//! hash covers, and the node that scores one checkpoint with it. The scoring
//! helper itself is tested by tools/test_blut_score.py.
//!
//! Each test holds one lock, points the snapshot store into a temporary
//! folder and works on a copy of tests/fixtures/exp_score_script (the scripts
//! of docs/EXPERIMENTS.md's digits example). The script reader and the
//! environment probe run `python3 -I`; nothing of the project runs.
#![cfg(unix)]

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use blut::exp::script_suite::{
    eval_args_with, files_of, helper_sha256, helper_source, pins, pins_with,
};
use blut::exp::{ids, spec, trial};
use blut::framework::Registry;
use blut_types::admission::ResourceNeeds;
use blut_types::cookbook::{NODE_RECIPE, NodeArgs, SmokeSpec};
use blut_types::experiment::{
    Direction, EvalSubject, ExperimentSpec, MetricPolicy, MetricRole, MetricSet, SuitePins,
    SuiteSpec, TrialKeys,
};
use serde_json::{Value, json};

static LOCK: Mutex<()> = Mutex::new(());

/// A copy of the fixture project with its spec directory, and the snapshot
/// store, in a temporary folder.
struct Project {
    _lock: std::sync::MutexGuard<'static, ()>,
    tmp: tempfile::TempDir,
    saved: Option<std::ffi::OsString>,
}

impl Project {
    fn new() -> Self {
        let lock = LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let tmp = tempfile::tempdir().unwrap();
        let saved = std::env::var_os("BLUT_CODE_DIR");
        // SAFETY: LOCK serializes every test of this binary, and none reads
        // the variable on another thread.
        unsafe { std::env::set_var("BLUT_CODE_DIR", tmp.path().join("store")) };
        let project = Self {
            _lock: lock,
            tmp,
            saved,
        };
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/exp_score_script");
        for name in ["train.py", "train_v2.py", "score.py"] {
            project.write(name, &std::fs::read_to_string(fixture.join(name)).unwrap());
        }
        project.write("data/test.npz", "test images v1");
        std::fs::create_dir_all(project.spec_dir()).unwrap();
        project
    }

    fn root(&self) -> PathBuf {
        self.tmp.path().canonicalize().unwrap().join("digits")
    }

    fn spec_dir(&self) -> PathBuf {
        self.root().join("experiments/digits")
    }

    fn write(&self, rel: &str, text: &str) {
        let path = self.root().join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }

    fn edit(&self, rel: &str, from: &str, to: &str) {
        let path = self.root().join(rel);
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains(from), "{rel} has no `{from}`");
        std::fs::write(path, text.replacen(from, to, 1)).unwrap();
    }

    /// A model directory `name` with a `model.pt`, and `blut-node.json` when
    /// `node` is set.
    fn model(&self, name: &str, node: Option<Value>) -> PathBuf {
        let dir = self
            .tmp
            .path()
            .canonicalize()
            .unwrap()
            .join("models")
            .join(name);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("model.pt"), format!("weights of {name}")).unwrap();
        if let Some(node) = node {
            std::fs::write(
                dir.join("blut-node.json"),
                serde_json::to_vec_pretty(&node).unwrap(),
            )
            .unwrap();
        }
        dir
    }

    fn hash(&self, spec: &ExperimentSpec) -> String {
        spec::suite_hash(spec, &self.spec_dir(), &Registry::new(), true).unwrap()
    }

    fn pins(&self, spec: &ExperimentSpec) -> SuitePins {
        pins(&Registry::new(), spec, &self.spec_dir()).unwrap()
    }

    /// `eval_args` with this project as the folder an environment is
    /// recorded for.
    fn eval(
        &self,
        spec: &ExperimentSpec,
        pins: &SuitePins,
        subject: &EvalSubject,
        smoke: Option<&SmokeSpec>,
    ) -> anyhow::Result<NodeArgs> {
        let root = self.root();
        let value = eval_args_with(spec, pins, subject, smoke, &mut || Ok(root.clone()))?;
        Ok(serde_json::from_value(value).unwrap())
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        // SAFETY: as in `new`; the lock is still held.
        unsafe {
            match self.saved.take() {
                Some(value) => std::env::set_var("BLUT_CODE_DIR", value),
                None => std::env::remove_var("BLUT_CODE_DIR"),
            }
        }
        make_writable(self.tmp.path());
    }
}

/// The store is read-only; make it removable.
fn make_writable(dir: &Path) {
    use std::os::unix::fs::PermissionsExt;
    for entry in walk(dir) {
        let mode = if entry.is_dir() { 0o755 } else { 0o644 };
        let _ = std::fs::set_permissions(&entry, std::fs::Permissions::from_mode(mode));
    }
}

fn walk(dir: &Path) -> Vec<PathBuf> {
    let mut out = vec![dir.to_path_buf()];
    let mut i = 0;
    while i < out.len() {
        let path = out[i].clone();
        i += 1;
        if path.is_dir() && !path.is_symlink() {
            let _ = std::fs::set_permissions(
                &path,
                std::os::unix::fs::PermissionsExt::from_mode(0o755),
            );
            if let Ok(read) = std::fs::read_dir(&path) {
                out.extend(read.flatten().map(|e| e.path()));
            }
        }
    }
    out
}

fn experiment(suite: SuiteSpec) -> ExperimentSpec {
    ExperimentSpec::new(
        "digits",
        NODE_RECIPE,
        "digits",
        "exp-digits.train",
        TrialKeys::new("seed"),
        suite,
        MetricSet::new(vec![
            MetricPolicy::new("accuracy", Direction::Maximize, MetricRole::Target)
                .with_min_effect(0.002),
        ]),
    )
}

fn score_suite() -> SuiteSpec {
    SuiteSpec::from_score("score.py:score").with_data(vec!["data/test.npz".into()])
}

/// `blut-node.json` of a model that `train_v2.py` trained.
fn trained_by_v2(code: &str, env: Option<&str>) -> Value {
    let mut node = json!({
        "schema": "blut.node-output/v1",
        "node": "exp-digits.train",
        "code": code,
        "pythonpath": ["."],
        "primary": "model",
        "outputs": {"model": {"kind": "exp-digits.model", "path": ".",
                              "loader": "train_v2.py:load_model"}}
    });
    if let Some(env) = env {
        node["env"] = json!(env);
    }
    node
}

const ARM_CODE: &str = "sha256:b7d2e5510c9e0000000000000000000000000000000000000000000000000000";

// ── what the suite hash covers ──────────────────────────────────────

#[test]
fn the_suite_is_score_py_and_what_it_imports_not_the_train_script() {
    let p = Project::new();
    let spec = experiment(score_suite());
    let pins = p.pins(&spec);
    assert_eq!(pins.entry, "score.py:score");
    assert_eq!(pins.pythonpath, ["."]);
    assert_eq!(pins.helper.as_deref(), Some(helper_sha256()));
    assert_eq!(pins.data.len(), 1);
    assert_eq!(pins.data[0].path, "data/test.npz");
    // `from train import load_model` is under the __main__ guard.
    assert_eq!(
        files_of(pins.code.as_deref().unwrap()).unwrap(),
        ["score.py"]
    );

    let before = p.hash(&spec);
    p.edit("train.py", "default=128", "default=256");
    p.write("train_v3.py", "print('another idea')\n");
    assert_eq!(
        p.hash(&spec),
        before,
        "a train script is not part of the suite"
    );

    p.edit("score.py", "range(0, len(x), 64)", "range(0, len(x), 32)");
    let edited = p.hash(&spec);
    assert_ne!(edited, before, "score.py is");

    p.edit(
        "score.py",
        "    d = np.load(\"data/test.npz\")",
        "    import metrics\n    d = np.load(\"data/test.npz\")",
    );
    p.write(
        "metrics.py",
        "def accuracy(p, y):\n    return float(p == y)\n",
    );
    let imported = p.hash(&spec);
    assert_ne!(imported, edited, "an import inside score() adds its file");
    let pins = p.pins(&spec);
    assert_eq!(
        files_of(pins.code.as_deref().unwrap()).unwrap(),
        ["metrics.py", "score.py"]
    );
    p.edit("metrics.py", "float(p == y)", "float(p != y)");
    assert_ne!(p.hash(&spec), imported, "a file score.py imports is");

    let data = p.hash(&spec);
    p.write("data/test.npz", "test images v2");
    assert_ne!(p.hash(&spec), data, "a [suite] data file is");

    let pins = p.pins(&spec);
    let other = pins_with(&Registry::new(), &spec, &p.spec_dir(), "sha256:other").unwrap();
    assert_ne!(
        ids::suite_hash(&serde_json::to_value(&pins).unwrap()),
        ids::suite_hash(&serde_json::to_value(&other).unwrap()),
        "the helper is"
    );
}

#[test]
fn a_file_of_the_same_name_elsewhere_is_left_out_and_suite_files_are_added() {
    let p = Project::new();
    p.write("tools/score.py", "print('not the suite')\n");
    p.write("labels.py", "LABELS = list(range(10))\n");
    let spec = experiment(score_suite());
    let pins = p.pins(&spec);
    assert_eq!(
        files_of(pins.code.as_deref().unwrap()).unwrap(),
        ["score.py"]
    );
    let before = p.hash(&spec);
    p.edit("tools/score.py", "not", "still not");
    assert_eq!(p.hash(&spec), before);

    let spec = experiment(score_suite().with_files(vec!["labels.py".into()]));
    let pins = p.pins(&spec);
    assert_eq!(
        files_of(pins.code.as_deref().unwrap()).unwrap(),
        ["labels.py", "score.py"]
    );
    let missing = experiment(score_suite().with_files(vec!["nope.py".into()]));
    let err = pins_with(&Registry::new(), &missing, &p.spec_dir(), "h")
        .unwrap_err()
        .to_string();
    assert!(err.contains("[suite] files holds `nope.py`"), "{err}");
}

#[test]
fn a_suite_loader_file_is_frozen_with_the_suite() {
    let p = Project::new();
    p.write(
        "loaders.py",
        "def load_checkpoint(path):\n    return {'path': path}\n",
    );
    let spec = experiment(score_suite().with_loader(Some("loaders.py:load_checkpoint".into())));
    let pins = p.pins(&spec);
    assert_eq!(
        files_of(pins.code.as_deref().unwrap()).unwrap(),
        ["loaders.py", "score.py"]
    );
}

// ── the node that scores one checkpoint ─────────────────────────────

#[test]
fn the_subjects_own_loader_wins_and_a_recipe_checkpoint_uses_the_suites() {
    let p = Project::new();
    let spec = experiment(
        score_suite()
            .with_loader(Some("score.py:load_checkpoint".into()))
            .with_python(Some("python3".into())),
    );
    let pins = p.pins(&spec);

    let arm = p.model("conv.s0", Some(trained_by_v2(ARM_CODE, None)));
    let subject = EvalSubject::new("conv.s0", "model-1", arm.display().to_string());
    let args = p.eval(&spec, &pins, &subject, None).unwrap();
    assert_eq!(args.id, "exp-digits.score");
    assert_eq!(
        args.code,
        pins.code.clone().unwrap(),
        "the suite's snapshot"
    );
    assert_eq!(args.pythonpath, pins.pythonpath);
    assert_eq!(args.helper.as_deref(), Some(helper_sha256()));
    assert_eq!(args.data, pins.data);
    let model = args.model.clone().unwrap();
    assert_eq!(
        model.loader, "train_v2.py:load_model",
        "the subject's loader wins"
    );
    assert_eq!(model.code, ARM_CODE);
    assert_eq!(model.pythonpath, ["."]);
    let env = args.env.clone().expect("the environment found now");
    assert!(env.starts_with("sha256:"), "{env}");
    let input = serde_json::to_value(&args.inputs["model"]).unwrap();
    assert_eq!(input["from"], "path");
    assert_eq!(input["path"], arm.display().to_string());
    assert_eq!(input["kind"], "exp-digits.model");
    assert_eq!(input["sha256"].as_str().unwrap().len(), 64, "{input}");
    assert_eq!(args.outputs["items"].kind, "blut.items");
    assert_eq!(args.gpus, 0);
    assert_eq!(
        args.run,
        [
            "python",
            "{helper}",
            "--score",
            "score.py:score",
            "--suite",
            ".",
            "--suite-path",
            ".",
            "--loader",
            "train_v2.py:load_model",
            "--code",
            "{model_code}",
            "--code-path",
            ".",
            "--model",
            "{in.model}",
            "--out",
            "{out.items}",
        ]
    );

    let recipe = p.model("recipe-ckpt", None);
    let subject = EvalSubject::new("champion", "model-0", recipe.display().to_string());
    let args = p.eval(&spec, &pins, &subject, None).unwrap();
    let model = args.model.unwrap();
    assert_eq!(model.loader, "score.py:load_checkpoint");
    assert_eq!(model.code, pins.code.clone().unwrap());
    assert_eq!(
        serde_json::to_value(&args.inputs["model"]).unwrap()["kind"],
        "checkpoint"
    );
    assert_eq!(args.env.as_deref(), Some(env.as_str()), "[suite] python");

    // The subject's recorded environment is used as it is: no project folder
    // is needed.
    let recorded = p.model("conv.s1", Some(trained_by_v2(ARM_CODE, Some(&env))));
    let subject = EvalSubject::new("conv.s1", "model-2", recorded.display().to_string());
    let value = eval_args_with(&spec, &pins, &subject, None, &mut || {
        anyhow::bail!("no project folder is needed")
    })
    .unwrap();
    assert_eq!(value["env"], json!(env));
}

#[test]
fn neither_loader_is_one_error_that_names_both_fixes() {
    let p = Project::new();
    let spec = experiment(score_suite().with_python(Some("python3".into())));
    let pins = p.pins(&spec);
    let recipe = p.model("recipe-ckpt", None);
    let subject = EvalSubject::new("champion", "model-0", recipe.display().to_string());
    let err = p
        .eval(&spec, &pins, &subject, None)
        .unwrap_err()
        .to_string();
    assert!(err.contains("loader = \"train.py:load_model\""), "{err}");
    assert!(
        err.contains("[suite] loader = \"score.py:load_checkpoint\""),
        "{err}"
    );

    let spec = experiment(score_suite().with_loader(Some("score.py:load_checkpoint".into())));
    let err = p
        .eval(&spec, &pins, &subject, None)
        .unwrap_err()
        .to_string();
    assert!(err.contains("[suite] python"), "{err}");
}

#[test]
fn smoke_needs_and_args_reach_the_command_line() {
    let p = Project::new();
    let spec = experiment(
        score_suite()
            .with_args(json!({"split": "test", "pad": "{x}"}))
            .with_needs(Some(ResourceNeeds::new().with_gpu(1, 0))),
    );
    let pins = p.pins(&spec);
    assert_eq!(pins.args, json!({"split": "test", "pad": "{x}"}));
    let env = {
        let with_python = experiment(
            score_suite()
                .with_loader(Some("score.py:load_checkpoint".into()))
                .with_python(Some("python3".into())),
        );
        let recipe = p.model("recipe-ckpt", None);
        let subject = EvalSubject::new("champion", "m", recipe.display().to_string());
        p.eval(&with_python, &p.pins(&with_python), &subject, None)
            .unwrap()
            .env
            .unwrap()
    };
    let arm = p.model("conv.s0", Some(trained_by_v2(ARM_CODE, Some(&env))));
    let subject = EvalSubject::new("conv.s0", "model-1", arm.display().to_string());
    let smoke = SmokeSpec::new(60).with_max_items(Some(64));
    let args = p.eval(&spec, &pins, &subject, Some(&smoke)).unwrap();
    assert_eq!(args.gpus, 1, "[suite] needs");
    assert_eq!(args.smoke, Some(smoke));
    let tail: Vec<&str> = args.run.iter().map(String::as_str).skip(18).collect();
    assert_eq!(
        tail,
        [
            "--max-items",
            "64",
            "--args",
            r#"{{"pad":"{{x}}","split":"test"}}"#
        ]
    );
}

#[test]
fn an_eval_plan_scores_and_reports() {
    let p = Project::new();
    let spec = experiment(
        score_suite()
            .with_loader(Some("score.py:load_checkpoint".into()))
            .with_python(Some("python3".into())),
    );
    let pins = p.pins(&spec);
    let recipe = p.model("recipe-ckpt", None);
    let subject = EvalSubject::new("champion", "m", recipe.display().to_string());
    let env = p.eval(&spec, &pins, &subject, None).unwrap().env.unwrap();
    let arm = p.model("conv.s0", Some(trained_by_v2(ARM_CODE, Some(&env))));
    let subject = EvalSubject::new("conv.s0", "model-1", arm.display().to_string());
    let mut reg = Registry::new();
    reg.register(Box::new(blut::commands::CommandsCookbook));
    let plan = trial::build_eval_plan(&reg, &spec, Some(&pins), &subject, None).unwrap();
    let view = trial::plan_view(&plan).unwrap();
    let stages: Vec<&str> = view.nodes.iter().map(|n| n.stage.as_str()).collect();
    assert_eq!(stages, ["node", "node_to_eval_report"]);
}

#[test]
fn only_this_builds_helper_is_known() {
    assert_eq!(
        helper_source(helper_sha256()),
        Some(blut::exp::script_suite::HELPER)
    );
    assert_eq!(helper_source("sha256:0000"), None);
    assert!(blut::exp::script_suite::HELPER.starts_with("# SPDX-License-Identifier: Apache-2.0\n"));
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/exp/blut_score.py");
    assert_eq!(
        std::fs::read_to_string(file).unwrap(),
        blut::exp::script_suite::HELPER
    );
}
