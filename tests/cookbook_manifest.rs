// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Package CF-manifest: `blut-cookbook.toml` v0.1, its command-line rules and
//! its reference document (docs/COOKBOOK_FORMAT.md).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use blut::cookbooks::argv::{self, Bindings, CALL_STUB};
use blut::cookbooks::manifest::{self, DeclSite};
use blut::cookbooks::schema::args_schema;
use blut::recipes::recipe::validate_args_against_schema;
use blut_types::cookbook::{ArgDecl, ArgType, NodeDecl};
use blut_types::experiment::FindingLevel;
use serde_json::{Map, Value, json};

/// Tests that change PATH or the current directory, or that start a program
/// found on PATH, hold this.
static PROCESS: Mutex<()> = Mutex::new(());

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn fixtures() -> PathBuf {
    root().join("tests/fixtures/cookbooks/manifest")
}

fn args(value: Value) -> Map<String, Value> {
    value.as_object().cloned().expect("an object")
}

fn paths(entries: &[(&str, &str)]) -> BTreeMap<String, PathBuf> {
    entries
        .iter()
        .map(|(k, v)| (k.to_string(), PathBuf::from(v)))
        .collect()
}

// ── the two examples ────────────────────────────────────────────────

#[test]
fn both_design_manifests_load() {
    let tiny = manifest::load_checked(&fixtures().join("tinyclf")).unwrap();
    assert!(tiny.warnings.is_empty(), "{:?}", tiny.warnings);
    let tiny = tiny.manifest;
    assert_eq!(tiny.schema, "blut.cookbook/v0.1");
    assert_eq!(tiny.name, "tinyclf");
    assert_eq!(tiny.version.as_deref(), Some("0.1.0"));
    assert_eq!(tiny.env.python.as_deref(), Some("python3"));
    let ids: Vec<&str> = tiny.nodes.iter().map(|n| n.id.as_str()).collect();
    assert_eq!(ids, ["train", "score"]);
    let train = &tiny.nodes[0];
    assert_eq!(train.call.as_deref(), Some("tinyclf:train"));
    assert!(train.run.is_empty());
    assert_eq!(train.needs.as_deref(), Some("cpu=1,ram=256M"));
    let shrink = &train.args["shrink"];
    assert_eq!(shrink.ty, ArgType::Float);
    assert_eq!(shrink.default, Some(json!(0.0)));
    assert_eq!((shrink.min, shrink.max), (Some(0.0), Some(1.0)));
    assert_eq!(
        train.inputs["data"].sample.as_deref(),
        Some("samples/train.csv")
    );
    assert_eq!(train.outputs["model"].kind, "tinyclf.model");
    assert_eq!(tiny.nodes[1].outputs["items"].kind, "blut.items");

    let spikes = manifest::load_checked(&fixtures().join("spikes")).unwrap();
    assert!(spikes.warnings.is_empty(), "{:?}", spikes.warnings);
    let spikes = spikes.manifest;
    assert_eq!(spikes.include, ["target/release/spikes"]);
    let detect = &spikes.nodes[0];
    assert_eq!(detect.run[0], "target/release/spikes");
    assert_eq!(detect.args["refractory"].ty, ArgType::Int);
    assert_eq!(detect.args["refractory"].min, Some(1.0));
    assert_eq!(detect.args["threshold"].default, Some(json!(4.0)));

    for node in tiny.nodes.iter().chain(&spikes.nodes) {
        assert!(manifest::validate_node(node, DeclSite::Cookbook).is_empty());
    }
}

/// The TOML blocks of `markdown` that are manifests.
fn manifest_blocks(markdown: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = markdown;
    while let Some(start) = rest.find("```toml\n") {
        let body = &rest[start + "```toml\n".len()..];
        let end = body.find("```").expect("a closed block");
        if body.starts_with("schema = \"blut.cookbook/") {
            out.push(body[..end].to_string());
        }
        rest = &body[end + 3..];
    }
    out
}

#[test]
fn the_format_document_shows_the_fixture_files_byte_for_byte() {
    // A Windows checkout may turn every line ending into CRLF; the repository
    // holds LF, and that is what is compared.
    let lf = |text: String| text.replace("\r\n", "\n");
    let doc = lf(std::fs::read_to_string(root().join("docs/COOKBOOK_FORMAT.md")).unwrap());
    let blocks = manifest_blocks(&doc);
    let files: Vec<String> = ["tinyclf", "spikes"]
        .iter()
        .map(|name| {
            lf(std::fs::read_to_string(fixtures().join(name).join("blut-cookbook.toml")).unwrap())
        })
        .collect();
    assert_eq!(blocks, files);
}

// ── invalid manifests ───────────────────────────────────────────────

/// Every error of `file`, which must fail to load.
fn errors_of(file: &str) -> Vec<String> {
    let text =
        std::fs::read_to_string(fixtures().join("invalid").join(format!("{file}.toml"))).unwrap();
    match manifest::parse(&text) {
        Ok(loaded) => panic!("{file} loaded: {:?}", loaded.manifest),
        Err(errors) => errors.errors,
    }
}

/// `errors` are exactly `expected`: one error per entry, on that line and
/// containing that text.
fn assert_errors(file: &str, expected: &[(usize, &str)]) {
    let errors = errors_of(file);
    assert_eq!(
        errors.len(),
        expected.len(),
        "{file}: expected {} errors, got {errors:#?}",
        expected.len()
    );
    for (line, text) in expected {
        let prefix = format!("line {line}: ");
        assert!(
            errors
                .iter()
                .any(|e| e.starts_with(&prefix) && e.contains(text)),
            "{file}: no error on line {line} with `{text}` in {errors:#?}"
        );
    }
}

#[test]
fn an_unknown_key_gets_a_suggestion() {
    assert_errors(
        "unknown_key",
        &[
            (3, "unknown key `abuot`; did you mean `about`?"),
            (8, "unknown key `neds`; did you mean `needs`?"),
        ],
    );
}

#[test]
fn a_reserved_key_is_refused_by_name() {
    assert_errors(
        "reserved_key",
        &[
            (3, "'service' is reserved and not supported in v0.1"),
            (8, "'predict' is reserved and not supported in v0.1"),
            (11, "'optional' is reserved and not supported in v0.1"),
        ],
    );
}

#[test]
fn schema_v0_2_is_refused_naming_the_versions_read() {
    assert_errors(
        "schema_v02",
        &[(
            1,
            "schema = \"blut.cookbook/v0.2\" is not a version this binary reads; it reads \"blut.cookbook/v0.1\"",
        )],
    );
}

#[test]
fn a_string_run_is_refused_with_a_hint() {
    assert_errors(
        "string_run",
        &[(
            6,
            "write it as a list of words, such as run = [\"python\", \"train.py\", \"--lr\", \"0.1\"]",
        )],
    );
}

#[test]
fn run_and_call_together_are_refused() {
    assert_errors("run_and_call", &[(7, "has both `run` and `call`")]);
}

#[test]
fn an_unknown_placeholder_is_refused() {
    assert_errors(
        "unknown_placeholder",
        &[(6, "unknown placeholder `{input.data}`")],
    );
}

#[test]
fn args_inside_a_longer_element_is_refused() {
    assert_errors(
        "args_inside",
        &[
            (6, "`--flags={args}`: {args} must be an element of its own"),
            // With {args} refused, lr reaches nothing: said too.
            (9, "argument 'lr' never reaches the program"),
        ],
    );
}

#[test]
fn an_input_missing_from_run_is_refused() {
    assert_errors(
        "input_missing",
        &[(9, "input 'data' does not appear in `run`")],
    );
}

#[test]
fn an_argument_named_in_is_refused() {
    assert_errors("arg_named_in", &[(9, "no argument may be called `in`")]);
}

#[test]
fn a_duplicate_id_is_refused_with_both_lines() {
    assert_errors(
        "duplicate_id",
        &[(9, "duplicate node id 'train' (first at line 5)")],
    );
}

#[test]
fn a_default_outside_its_range_is_refused() {
    assert_errors(
        "default_out_of_range",
        &[(
            9,
            "argument 'refractory': the default 0 is below the minimum 1",
        )],
    );
}

#[test]
fn a_smoke_value_of_the_wrong_type_is_refused() {
    assert_errors(
        "smoke_wrong_type",
        &[(7, "smoke value of 'steps': \"few\" is not of type int")],
    );
}

#[test]
fn a_path_with_dotdot_is_refused() {
    assert_errors(
        "path_dotdot",
        &[(
            9,
            "sample `../elsewhere/train.csv`: must stay inside the folder",
        )],
    );
}

#[test]
fn an_absolute_data_path_is_refused_in_a_cookbook_only() {
    assert_errors(
        "absolute_data",
        &[(
            7,
            "data `/srv/data/train.npz`: must be relative to the folder",
        )],
    );
    let node = NodeDecl::running("train", vec!["prog".to_string()]).with_data(vec![
        "/srv/data/train.npz".to_string(),
        "~/data/x.npz".to_string(),
    ]);
    assert!(manifest::validate_node(&node, DeclSite::Experiment).is_empty());
    let cookbook = manifest::validate_node(&node, DeclSite::Cookbook);
    assert_eq!(cookbook.len(), 2, "{cookbook:?}");
    let escaping = node.with_data(vec!["../up.npz".to_string()]);
    assert_eq!(
        manifest::validate_node(&escaping, DeclSite::Experiment).len(),
        1
    );
}

#[test]
fn env_pass_of_a_credential_is_refused() {
    assert_errors(
        "env_pass_secret",
        &[(7, "env_pass names HF_TOKEN, which holds a credential")],
    );
}

#[test]
fn a_dotted_cookbook_name_is_refused() {
    assert_errors("dotted_name", &[(2, "name = \"my.demo\" has a dot")]);
}

#[test]
fn a_cookbook_name_starting_with_exp_is_refused() {
    assert_errors(
        "exp_name",
        &[(2, "name = \"exp-digits\" starts with `exp-`")],
    );
}

#[test]
fn every_error_of_a_file_is_reported_at_once() {
    assert_errors(
        "everything",
        &[
            (1, "is not a version this binary reads"),
            (2, "starts with `exp-`"),
            (3, "'image' is reserved"),
            (7, "`run` is a string"),
            (11, "no argument may be called `in`"),
            (15, "duplicate node id 'train' (first at line 6)"),
            (16, "`a{args}`: {args} must be an element of its own"),
            (16, "{in.missing} names no declared input"),
            (17, "env_pass names GITHUB_TOKEN"),
            (18, "data `../up.npz`: must stay inside the folder"),
            (21, "the default 0 is below the minimum 1"),
            (21, "argument 'steps' never reaches the program"),
        ],
    );
    // The bool with default true and no `off` is a warning only, and the
    // file's errors are what stops it.
}

#[test]
fn a_bool_with_default_true_and_no_off_is_a_warning() {
    let text = "schema = \"blut.cookbook/v0.1\"\nname = \"demo\"\n\n[[node]]\nid = \"train\"\nrun = [\"prog\", \"{args}\"]\n\n[node.args]\namp = true\n";
    let loaded = manifest::parse(text).unwrap();
    assert_eq!(loaded.warnings.len(), 1, "{:?}", loaded.warnings);
    assert!(
        loaded.warnings[0].starts_with("line 9: ")
            && loaded.warnings[0].contains("setting it to false will be refused"),
        "{:?}",
        loaded.warnings
    );
    let node = &loaded.manifest.nodes[0];
    let findings = manifest::validate_node(node, DeclSite::Cookbook);
    assert_eq!(findings.len(), 1);
    assert_eq!(findings[0].level, FindingLevel::Warn);
}

#[test]
fn parse_args_table_reads_full_and_short_forms_and_lists_every_error() {
    let table: toml::Value = toml::from_str(
        "lr = 0.001\nsteps = 3000\namp = { type = \"bool\", default = false, off = \"--no-amp\" }\nlayers = [64, 64]\n",
    )
    .unwrap();
    let decls = manifest::parse_args_table(&table).unwrap();
    assert_eq!(decls["lr"], ArgDecl::from_scalar(json!(0.001)));
    assert_eq!(decls["steps"].ty, ArgType::Int);
    assert_eq!(decls["amp"].off.as_deref(), Some("--no-amp"));
    assert_eq!(decls["layers"].ty, ArgType::List);

    let bad: toml::Value =
        toml::from_str("a = { type = \"flaot\" }\nb = { typ = \"int\", default = 1 }\n").unwrap();
    let errors = manifest::parse_args_table(&bad).unwrap_err();
    assert_eq!(errors.len(), 2, "{errors:?}");
    assert!(errors[0].contains("did you mean `float`?"), "{errors:?}");
    assert!(errors[1].contains("did you mean `type`?"), "{errors:?}");
}

#[test]
fn load_reads_only_the_manifest_and_names_the_file() {
    let dir = tempfile::tempdir().unwrap();
    let error = manifest::load(dir.path()).unwrap_err().to_string();
    assert!(error.contains("blut-cookbook.toml"), "{error}");
    std::fs::write(
        dir.path().join("blut-cookbook.toml"),
        "schema = \"blut.cookbook/v0.1\"\nname = \"demo\"\n",
    )
    .unwrap();
    let error = manifest::load(dir.path()).unwrap_err().to_string();
    assert!(
        error.contains("blut-cookbook.toml: 1 problem") && error.contains("declares no node"),
        "{error}"
    );
}

// ── the command line ────────────────────────────────────────────────

#[test]
fn render_golden() {
    let decls: BTreeMap<String, ArgDecl> = [
        ("text", ArgDecl::new(ArgType::Str)),
        ("lr", ArgDecl::from_scalar(json!(0.001))),
        ("steps", ArgDecl::from_scalar(json!(3000))),
        (
            "layers",
            ArgDecl::new(ArgType::List).with_default(Some(json!([]))),
        ),
        ("names", ArgDecl::new(ArgType::List)),
        (
            "skip",
            ArgDecl::new(ArgType::Str).with_default(Some(Value::Null)),
        ),
        ("config", ArgDecl::new(ArgType::Json)),
        (
            "seed",
            ArgDecl::new(ArgType::Int).with_default(Some(json!(0))),
        ),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    let values = args(json!({
        "text": "two words, \"quoted\" and $HOME\nnext line",
        "names": ["a b", 3, true],
        "config": {"b": [1, 2], "a": "x y"},
    }));
    let work = Path::new("/work/copy");
    let out = Path::new("/runs/out");
    let inputs = paths(&[("data", "/data/train.csv")]);
    let outputs = paths(&[("model", "/runs/out/model")]);
    let run: Vec<String> = [
        "python",
        "train.py",
        "{args}",
        "--data={in.data}",
        "--model",
        "{out.model}",
        "--dir",
        "{out}",
        "--literal={{seed}}",
        "--interp",
        "python",
        "--lr-again",
        "{args.lr}",
    ]
    .map(String::from)
    .to_vec();
    let b = Bindings::new(&values, &decls, work, out)
        .with_seed(Some(7))
        .with_inputs(&inputs)
        .with_outputs(&outputs)
        .with_python(Some(Path::new("/env/bin/python3")));
    let argv = argv::render(&run, None, &b).unwrap();
    let expected: Vec<String> = [
        "/env/bin/python3",
        "train.py",
        "--config",
        r#"{"a":"x y","b":[1,2]}"#,
        "--lr",
        "0.001",
        "--names",
        "a b",
        "3",
        "true",
        "--seed",
        "7",
        "--steps",
        "3000",
        "--text",
        "two words, \"quoted\" and $HOME\nnext line",
        "--data=/data/train.csv",
        "--model",
        "/runs/out/model",
        "--dir",
        "/runs/out",
        "--literal={seed}",
        "--interp",
        "python",
        "--lr-again",
        "0.001",
    ]
    .map(String::from)
    .to_vec();
    assert_eq!(argv, expected);
    assert_eq!(
        argv::shell_line(&argv[14..16]),
        "--text 'two words, \"quoted\" and $HOME\nnext line'"
    );

    // `call`: one fixed line, the function's name, and JSON.
    let call = argv::render(&[], Some("tinyclf:train"), &b).unwrap();
    assert_eq!(
        call[..4],
        ["/env/bin/python3", "-c", CALL_STUB, "tinyclf:train"]
    );
    let kwargs: Value = serde_json::from_str(&call[4]).unwrap();
    assert_eq!(
        kwargs,
        json!({
            "config": {"a": "x y", "b": [1, 2]},
            "data": "/data/train.csv",
            "layers": [],
            "lr": 0.001,
            "model": "/runs/out/model",
            "names": ["a b", 3, true],
            "seed": 7,
            "skip": null,
            "steps": 3000,
            "text": "two words, \"quoted\" and $HOME\nnext line",
        })
    );
}

#[test]
fn render_refuses_what_would_not_reach_the_program() {
    let decls: BTreeMap<String, ArgDecl> =
        [("lr".to_string(), ArgDecl::from_scalar(json!(0.1)))].into();
    let work = Path::new("/w");
    let run = vec!["prog".to_string(), "{args}".to_string()];
    let typo = args(json!({"rl": 0.2}));
    let error = argv::render(&run, None, &Bindings::new(&typo, &decls, work, work))
        .unwrap_err()
        .to_string();
    assert!(error.contains("'rl' is not declared"), "{error}");
    let wrong = args(json!({"lr": "fast"}));
    assert!(argv::render(&run, None, &Bindings::new(&wrong, &decls, work, work)).is_err());
    let required: BTreeMap<String, ArgDecl> =
        [("x".to_string(), ArgDecl::new(ArgType::Int))].into();
    let none = Map::new();
    let error = argv::render(&run, None, &Bindings::new(&none, &required, work, work))
        .unwrap_err()
        .to_string();
    assert!(error.contains("'x' is required"), "{error}");
}

/// What `{args}` gives for a bool `amp`.
fn bool_case(default: bool, value: bool, off: Option<&str>) -> anyhow::Result<Vec<String>> {
    let decls: BTreeMap<String, ArgDecl> = [(
        "amp".to_string(),
        ArgDecl::new(ArgType::Bool)
            .with_default(Some(json!(default)))
            .with_off(off.map(String::from)),
    )]
    .into();
    let values = args(json!({ "amp": value }));
    let run = vec!["prog".to_string(), "{args}".to_string()];
    let work = Path::new("/w");
    argv::render(&run, None, &Bindings::new(&values, &decls, work, work))
        .map(|argv| argv[1..].to_vec())
}

#[test]
fn bool_table() {
    let none: Vec<String> = Vec::new();
    for off in [None, Some("--no-amp")] {
        assert_eq!(bool_case(false, false, off).unwrap(), none, "{off:?}");
        assert_eq!(bool_case(false, true, off).unwrap(), ["--amp"], "{off:?}");
        assert_eq!(bool_case(true, true, off).unwrap(), none, "{off:?}");
    }
    assert_eq!(
        bool_case(true, false, Some("--no-amp")).unwrap(),
        ["--no-amp"]
    );
    // The one impossible case: never dropped in silence.
    let error = bool_case(true, false, None).unwrap_err().to_string();
    assert!(
        error.contains("argument 'amp' is false") && error.contains("off"),
        "{error}"
    );
}

#[test]
fn a_relative_program_is_the_file_inside_work_never_the_callers() {
    let _guard = PROCESS.lock().unwrap_or_else(|e| e.into_inner());
    let caller = tempfile::tempdir().unwrap();
    let work = tempfile::tempdir().unwrap();
    for (dir, who) in [(caller.path(), "caller"), (work.path(), "work")] {
        let bin = dir.join("target/release");
        std::fs::create_dir_all(&bin).unwrap();
        let program = bin.join("spikes");
        std::fs::write(&program, format!("#!/bin/sh\necho {who}\n")).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
    }
    let before = std::env::current_dir().unwrap();
    std::env::set_current_dir(caller.path()).unwrap();
    let decls = BTreeMap::new();
    let values = Map::new();
    let run = vec!["target/release/spikes".to_string(), "detect".to_string()];
    let rendered = argv::render(
        &run,
        None,
        &Bindings::new(&values, &decls, work.path(), work.path()),
    );
    let dotted = argv::render(
        &["./target/release/spikes".to_string()],
        None,
        &Bindings::new(&values, &decls, work.path(), work.path()),
    );
    std::env::set_current_dir(before).unwrap();
    let argv = rendered.unwrap();
    let inside = work.path().join("target").join("release").join("spikes");
    assert_eq!(PathBuf::from(&argv[0]), inside);
    assert_eq!(PathBuf::from(&dotted.unwrap()[0]), inside);
    #[cfg(unix)]
    {
        let out = std::process::Command::new(&argv[0])
            .arg(&argv[1])
            .current_dir(caller.path())
            .output()
            .unwrap();
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "work");
    }
    let escaping = argv::render(
        &["../spikes".to_string()],
        None,
        &Bindings::new(&values, &decls, work.path(), work.path()),
    );
    assert!(escaping.is_err());
}

#[cfg(unix)]
fn python3() -> Option<PathBuf> {
    which::which("python3").ok()
}

#[cfg(unix)]
#[test]
fn a_list_reaches_argparse_as_items_and_call_passes_values_unchanged() {
    let _guard = PROCESS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(python) = python3() else {
        eprintln!("skipped: python3 not on PATH");
        return;
    };
    let work = tempfile::tempdir().unwrap();
    std::fs::write(
        work.path().join("prog.py"),
        "import argparse, json\n\
         p = argparse.ArgumentParser()\n\
         p.add_argument('--names', nargs='*', default=[])\n\
         p.add_argument('--text')\n\
         p.add_argument('--out')\n\
         a = p.parse_args()\n\
         open(a.out, 'w').write(json.dumps({'names': a.names, 'text': a.text}))\n",
    )
    .unwrap();
    std::fs::write(
        work.path().join("probe.py"),
        "import json\n\
         def run(flag, nothing, items, result):\n\
         \x20   open(result, 'w').write(json.dumps({'flag': flag, 'nothing': nothing, 'items': items, 'types': [type(flag).__name__, type(nothing).__name__, type(items).__name__]}))\n",
    )
    .unwrap();

    let decls: BTreeMap<String, ArgDecl> = [
        ("names".to_string(), ArgDecl::new(ArgType::List)),
        ("text".to_string(), ArgDecl::new(ArgType::Str)),
    ]
    .into();
    let values = args(json!({"names": ["a b", "c"], "text": "it's $x\n"}));
    let out = work.path().join("parsed.json");
    let outputs: BTreeMap<String, PathBuf> = [("parsed".to_string(), out.clone())].into();
    let run: Vec<String> = ["python", "prog.py", "{args}", "--out", "{out.parsed}"]
        .map(String::from)
        .to_vec();
    let b = Bindings::new(&values, &decls, work.path(), work.path())
        .with_outputs(&outputs)
        .with_python(Some(&python));
    let argv = argv::render(&run, None, &b).unwrap();
    let status = std::process::Command::new(&argv[0])
        .args(&argv[1..])
        .current_dir(work.path())
        .env_clear()
        .status()
        .unwrap();
    assert!(status.success());
    let parsed: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(parsed, json!({"names": ["a b", "c"], "text": "it's $x\n"}));

    let decls: BTreeMap<String, ArgDecl> = [
        (
            "flag".to_string(),
            ArgDecl::new(ArgType::Bool).with_default(Some(json!(false))),
        ),
        ("nothing".to_string(), ArgDecl::new(ArgType::Json)),
        ("items".to_string(), ArgDecl::new(ArgType::List)),
    ]
    .into();
    let values = args(json!({"flag": true, "nothing": null, "items": [1, "two", [3]]}));
    let result = work.path().join("result.json");
    let outputs: BTreeMap<String, PathBuf> = [("result".to_string(), result.clone())].into();
    let b = Bindings::new(&values, &decls, work.path(), work.path())
        .with_outputs(&outputs)
        .with_python(Some(&python));
    let argv = argv::render(&[], Some("probe:run"), &b).unwrap();
    let status = std::process::Command::new(&argv[0])
        .args(&argv[1..])
        .current_dir(work.path())
        .env_clear()
        .status()
        .unwrap();
    assert!(status.success());
    let got: Value = serde_json::from_str(&std::fs::read_to_string(&result).unwrap()).unwrap();
    assert_eq!(
        got,
        json!({
            "flag": true,
            "nothing": null,
            "items": [1, "two", [3]],
            "types": ["bool", "NoneType", "list"],
        })
    );
}

// ── the args schema ─────────────────────────────────────────────────

#[test]
fn the_args_schema_refuses_a_misspelled_and_a_mistyped_arg() {
    let spikes = manifest::load(&fixtures().join("spikes")).unwrap();
    let schema = args_schema(&spikes.nodes[0].args);
    assert!(schema.get("$ref").is_some() && schema.get("definitions").is_some());

    let good = json!({"threshold": 3.5, "refractory": 10});
    validate_args_against_schema("spikes.detect", &schema, &good).unwrap();
    let misspelled = json!({"threshold": 3.5, "refractry": 10});
    let error = validate_args_against_schema("spikes.detect", &schema, &misspelled)
        .unwrap_err()
        .to_string();
    assert!(error.contains("refractry"), "{error}");
    let mistyped = json!({"threshold": "high", "refractory": 10});
    let error = validate_args_against_schema("spikes.detect", &schema, &mistyped)
        .unwrap_err()
        .to_string();
    assert!(error.contains("threshold"), "{error}");

    // The probe can fail: the same schema without `definitions` is not
    // checked at all, so this test would catch a schema of that shape.
    let mut flat = schema.clone();
    let root = flat["definitions"]["Args"].clone();
    flat = root;
    assert!(validate_args_against_schema("spikes.detect", &flat, &misspelled).is_ok());

    // A required argument (no default) is required by the schema too.
    let required: BTreeMap<String, ArgDecl> =
        [("x".to_string(), ArgDecl::new(ArgType::Int))].into();
    assert!(validate_args_against_schema("n", &args_schema(&required), &json!({})).is_err());
}

// ── nothing runs ────────────────────────────────────────────────────

#[cfg(unix)]
#[test]
fn loading_a_manifest_starts_no_program() {
    use std::os::unix::fs::PermissionsExt;
    let _guard = PROCESS.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = tempfile::tempdir().unwrap();
    let log = scratch.path().join("calls.log");
    let shims = scratch.path().join("shims");
    std::fs::create_dir_all(&shims).unwrap();
    let shim = |path: &Path, name: &str| {
        std::fs::write(
            path,
            format!("#!/bin/sh\necho {name} \"$@\" >> '{}'\n", log.display()),
        )
        .unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
    };
    for name in ["git", "python", "python3", "sh", "bash"] {
        shim(&shims.join(name), name);
    }

    // A cookbook with things that must not run: an interpreter in .venv, a
    // git fsmonitor hook, and a module with an import side effect.
    let folder = scratch.path().join("tinyclf");
    std::fs::create_dir_all(folder.join(".venv/bin")).unwrap();
    std::fs::create_dir_all(folder.join(".git")).unwrap();
    std::fs::create_dir_all(folder.join("src/tinyclf")).unwrap();
    std::fs::copy(
        fixtures().join("tinyclf/blut-cookbook.toml"),
        folder.join("blut-cookbook.toml"),
    )
    .unwrap();
    shim(&folder.join(".venv/bin/python"), "venv-python");
    shim(&folder.join("fsmonitor.sh"), "fsmonitor");
    std::fs::write(
        folder.join(".git/config"),
        format!(
            "[core]\n\tfsmonitor = {}\n",
            folder.join("fsmonitor.sh").display()
        ),
    )
    .unwrap();
    std::fs::write(
        folder.join("src/tinyclf/__init__.py"),
        format!("open('{}', 'a').write('imported\\n')\n", log.display()),
    )
    .unwrap();

    let before = std::env::var_os("PATH");
    // SAFETY: every test of this file that reads PATH or starts a program
    // holds PROCESS, and no other thread of this binary reads the variable.
    unsafe { std::env::set_var("PATH", &shims) };
    let loaded = manifest::load(&folder);
    match &before {
        Some(path) => unsafe { std::env::set_var("PATH", path) },
        None => unsafe { std::env::remove_var("PATH") },
    }
    let loaded = loaded.unwrap();
    assert_eq!(loaded.name, "tinyclf");

    // The probe can fire: a shim on that PATH does record a call.
    let calls = std::fs::read_to_string(&log).unwrap_or_default();
    assert_eq!(calls, "", "loading a manifest started programs");
    std::process::Command::new(shims.join("git"))
        .arg("status")
        .status()
        .unwrap();
    assert_eq!(std::fs::read_to_string(&log).unwrap(), "git status\n");
}
