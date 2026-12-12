// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Tests of the script reader, from Rust. tools/test_read_script.py covers
//! the reader's own cases.

use std::path::PathBuf;

use super::*;
use crate::snapshot::code::tests::{Kit, write};

fn python() -> PathBuf {
    which::which("python3").expect("python3 on PATH")
}

/// DESIGN.md's digits project, copied into `dir`.
fn digits(dir: &Path) {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/snapshot/digits");
    for rel in ["train.py", "score.py", "data/train.npz", "data/test.npz"] {
        let text = std::fs::read_to_string(fixtures.join(rel)).unwrap();
        write(dir, rel, &text);
    }
}

#[test]
fn reads_the_design_train_script() {
    let kit = Kit::new();
    let root = kit.folder("digits");
    digits(&root);
    let facts = read(&python(), &root.join("train.py")).unwrap();
    assert_eq!(
        facts.args.keys().map(String::as_str).collect::<Vec<_>>(),
        ["lr", "steps", "width"]
    );
    let lr = &facts.args["lr"];
    assert_eq!(lr.ty, ArgType::Float);
    assert_eq!(lr.default, Some(serde_json::json!(0.001)));
    assert_eq!(facts.args["width"].ty, ArgType::Int);
    assert_eq!(facts.args["width"].default, Some(serde_json::json!(128)));
    assert_eq!(
        facts.path_args,
        BTreeMap::from([("data".to_string(), "data/train.npz".to_string())])
    );
    assert!(facts.flags.contains(&"--seed".to_string()));
    assert!(facts.flags.contains(&"--out".to_string()));
    assert!(facts.functions.contains(&"load_model".to_string()));
    assert!(facts.main_guard);
    assert!(facts.mentions_seed);
    assert!(facts.unreadable.is_empty(), "{:?}", facts.unreadable);
    assert!(facts.fetches.is_empty());
}

#[test]
fn argument_kinds_and_nothing_runs() {
    let kit = Kit::new();
    let root = kit.folder("p");
    let marker = root.join("marker");
    let script = write(
        &root,
        "kinds.py",
        &format!(
            "import argparse\n\
             open({m:?}, 'w').write('ran')\n\
             p = argparse.ArgumentParser()\n\
             p.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)\n\
             p.add_argument('--no-ema', dest='ema', action='store_false')\n\
             p.add_argument('--layers', type=int, nargs='+', default=[2, 3])\n\
             p.add_argument('--tag', action='append')\n\
             p.add_argument('--opt', choices=['adam', 'sgd'], default='adam', help='Optimizer.')\n",
            m = marker.display().to_string()
        ),
    );
    let facts = read(&python(), &script).unwrap();
    assert!(!marker.exists(), "reading the script ran it");
    let amp = &facts.args["amp"];
    assert_eq!(amp.ty, ArgType::Bool);
    assert_eq!(amp.off.as_deref(), Some("--no-amp"));
    let ema = &facts.args["ema"];
    assert_eq!(ema.ty, ArgType::Bool);
    assert_eq!(ema.default, Some(serde_json::json!(true)));
    assert_eq!(ema.off.as_deref(), Some("--no-ema"));
    assert_eq!(facts.args["layers"].ty, ArgType::List);
    assert_eq!(
        facts.args["opt"].choices,
        [serde_json::json!("adam"), serde_json::json!("sgd")]
    );
    assert_eq!(facts.args["opt"].about.as_deref(), Some("Optimizer."));
    assert!(!facts.args.contains_key("tag"));
    assert_eq!(facts.unreadable, ["line 7: --tag: action append"]);

    let bad = write(&root, "bad.py", "def broken(:\n");
    let err = format!("{:#}", read(&python(), &bad).unwrap_err());
    assert!(err.contains("py_compile"), "{err}");
}

#[test]
fn import_closure_follows_project_imports_only() {
    let kit = Kit::new();
    let root = kit.folder("p");
    write(
        &root,
        "main.py",
        "import helper\nimport numpy\nfrom . import sibling\n\n\
         def later():\n    from pkg import thing\n    return thing\n\n\
         if __name__ == '__main__':\n    import cli_only\n",
    );
    write(&root, "helper.py", "import pkgx\n");
    write(&root, "sibling.py", "");
    write(&root, "pkg/__init__.py", "thing = 1\n");
    write(&root, "cli_only.py", "");
    write(&root, "libs/x/src/pkgx/__init__.py", "");
    write(
        &root,
        ".venv/lib/python3.12/site-packages/numpy/__init__.py",
        "",
    );
    let closure = import_closure(
        &python(),
        &root,
        "main.py",
        &[".".into(), "libs/x/src".into()],
    )
    .unwrap();
    assert_eq!(
        closure,
        [
            "helper.py",
            "libs/x/src/pkgx/__init__.py",
            "main.py",
            "pkg/__init__.py",
            "sibling.py"
        ]
    );

    let digits_root = kit.folder("digits");
    digits(&digits_root);
    assert_eq!(
        import_closure(&python(), &digits_root, "score.py", &[".".into()]).unwrap(),
        ["score.py"]
    );
}
