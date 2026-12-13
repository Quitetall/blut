// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Tests of environment snapshots, against a virtual environment made
//! without pip and filled with fixture distributions.

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use super::*;
use crate::snapshot::code::tests::{Kit, write};
use crate::snapshot::code::{CodeRules, materialize, take};

/// A virtual environment without pip, and its site-packages.
struct Venv {
    python: PathBuf,
    site: PathBuf,
}

fn venv(at: &Path) -> Venv {
    let python3 = which::which("python3").expect("python3 on PATH");
    let mut cmd = Command::new(&python3);
    cmd.args(["-m", "venv", "--without-pip"]).arg(at);
    let out = run_bounded(&mut cmd, Duration::from_secs(60), "python3 -m venv").unwrap();
    assert!(
        out.status.success(),
        "python3 -m venv: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let python = at.join("bin/python");
    let mut cmd = Command::new(&python);
    cmd.args([
        "-I",
        "-c",
        "import sysconfig; print(sysconfig.get_paths()['purelib'])",
    ]);
    let out = run_bounded(&mut cmd, CALL_TIMEOUT, "purelib").unwrap();
    let site = PathBuf::from(String::from_utf8(out.stdout).unwrap().trim());
    assert!(site.is_dir(), "{}", site.display());
    Venv { python, site }
}

/// A distribution's metadata folder.
fn dist(site: &Path, name: &str, version: &str, direct_url: Option<String>, files: &[&str]) {
    let info = format!("{}-{version}.dist-info", name.replace('-', "_"));
    write(
        site,
        &format!("{info}/METADATA"),
        &format!("Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"),
    );
    let mut record: Vec<String> = files.iter().map(|f| format!("{f},,")).collect();
    record.push(format!("{info}/METADATA,,"));
    record.push(format!("{info}/RECORD,,"));
    if let Some(url) = direct_url {
        write(site, &format!("{info}/direct_url.json"), &url);
        record.push(format!("{info}/direct_url.json,,"));
    }
    write(site, &format!("{info}/RECORD"), &(record.join("\n") + "\n"));
}

fn remove_dist(site: &Path, name: &str, version: &str) {
    std::fs::remove_dir_all(site.join(format!("{}-{version}.dist-info", name.replace('-', "_"))))
        .unwrap();
}

fn editable_url(path: &Path) -> Option<String> {
    Some(format!(
        r#"{{"url": "file://{}", "dir_info": {{"editable": true}}}}"#,
        path.display()
    ))
}

/// The project and its environment:
/// - `alpha`, editable through a plain .pth line, from `libs/alpha/src`;
/// - `beta`, editable through a setuptools finder, from `pkgs/beta`;
/// - `gamma`, editable and nested deep, from `sdk/bindings/gamma/python`;
/// - `delta`, installed from an index;
/// - `eps`, installed (not editable) from a local folder.
fn fixture(kit: &Kit) -> (PathBuf, Venv) {
    let root = kit.folder("project");
    write(&root, "train.py", "import alpha, beta, gamma\n");
    for (dir, module) in [
        ("libs/alpha/src/alpha", "alpha"),
        ("pkgs/beta/beta", "beta"),
        ("sdk/bindings/gamma/python/gamma", "gamma"),
    ] {
        write(
            &root,
            &format!("{dir}/__init__.py"),
            &format!("NAME = {module:?}\n"),
        );
    }
    let env = venv(&kit.path().join("venv"));
    let site = &env.site;

    write(
        site,
        "_alpha.pth",
        &format!("{}\n", root.join("libs/alpha/src").display()),
    );
    dist(
        site,
        "alpha",
        "1.0",
        editable_url(&root.join("libs/alpha")),
        &["_alpha.pth"],
    );

    let finder = format!(
        "import sys\n\
         from importlib.util import spec_from_file_location\n\
         MAPPING: dict[str, str] = {{'beta': {:?}}}\n\
         class _Finder:\n\
         \x20   @classmethod\n\
         \x20   def find_spec(cls, fullname, path=None, target=None):\n\
         \x20       if fullname in MAPPING:\n\
         \x20           init = MAPPING[fullname] + '/__init__.py'\n\
         \x20           return spec_from_file_location(fullname, init, \
         submodule_search_locations=[MAPPING[fullname]])\n\
         \x20       return None\n\
         def install():\n\
         \x20   sys.meta_path.append(_Finder)\n",
        root.join("pkgs/beta/beta").display().to_string()
    );
    write(site, "__editable___beta_1_0_finder.py", &finder);
    write(
        site,
        "__editable__.beta-1.0.pth",
        "import __editable___beta_1_0_finder; __editable___beta_1_0_finder.install()\n",
    );
    dist(
        site,
        "beta",
        "1.0",
        editable_url(&root.join("pkgs/beta")),
        &[
            "__editable___beta_1_0_finder.py",
            "__editable__.beta-1.0.pth",
        ],
    );

    write(
        site,
        "gamma.pth",
        &format!("{}\n", root.join("sdk/bindings/gamma/python").display()),
    );
    dist(
        site,
        "gamma",
        "0.3.0",
        editable_url(&root.join("sdk/bindings/gamma")),
        &["gamma.pth"],
    );

    write(site, "delta/__init__.py", "");
    dist(site, "delta", "2.0", None, &["delta/__init__.py"]);

    write(site, "eps/__init__.py", "BUILD = 1\n");
    dist(
        site,
        "eps",
        "0.1.0",
        Some(format!(
            r#"{{"url": "file://{}", "dir_info": {{}}}}"#,
            kit.path().join("eps-src").display()
        )),
        &["eps/__init__.py"],
    );
    (root, env)
}

fn find<'a>(env: &'a EnvSnapshot, name: &str) -> &'a PackageRef {
    env.packages.iter().find(|p| p.name == name).unwrap()
}

/// Where `python` imports each of `modules` from, with `PYTHONPATH`.
fn resolved(python: &Path, cwd: &Path, pythonpath: &[PathBuf], modules: &[&str]) -> Vec<String> {
    let code = format!(
        "import importlib, json\nprint(json.dumps([importlib.import_module(m).__file__ for m in {modules:?}]))"
    );
    let joined = std::env::join_paths(pythonpath).unwrap();
    let mut cmd = Command::new(python);
    cmd.args(["-c", &code])
        .env_clear()
        .env("PYTHONPATH", joined)
        .current_dir(cwd);
    let out = run_bounded(&mut cmd, CALL_TIMEOUT, "python").unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

#[test]
fn probe_reads_editable_roots_and_the_copy_wins() {
    let kit = Kit::new();
    let (root, env) = fixture(&kit);
    let snap = probe(&env.python, &root, &[]).unwrap();
    let names: Vec<&str> = snap.packages.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, ["alpha", "beta", "delta", "eps", "gamma"]);
    assert!(!names.contains(&"pip"));
    assert_eq!(
        find(&snap, "alpha").roots,
        [root.join("libs/alpha/src").to_str().unwrap()]
    );
    assert_eq!(
        find(&snap, "beta").roots,
        [root.join("pkgs/beta").to_str().unwrap()]
    );
    assert_eq!(find(&snap, "delta").source, None);
    assert!(
        find(&snap, "eps")
            .source
            .as_ref()
            .unwrap()
            .starts_with("sha256:")
    );
    assert_eq!(
        find(&snap, "alpha").source,
        None,
        "inside the project: the snapshot has it"
    );
    assert_eq!(snap.python_paths, [env.python.to_str().unwrap()]);
    assert_eq!(interpreter(&snap.id).unwrap(), env.python);

    let roots = import_roots(&snap, &root);
    assert_eq!(
        roots,
        [
            ".",
            "libs/alpha/src",
            "pkgs/beta",
            "sdk/bindings/gamma/python"
        ]
    );

    // With those folders of a copy on PYTHONPATH, every module comes from the
    // copy, although the live project is installed editable.
    let code = take(
        &root,
        &CodeRules {
            import_roots: roots.clone(),
            ..CodeRules::default()
        },
    )
    .unwrap();
    let copy = kit.path().join("copy");
    materialize(&code.id, &copy).unwrap();
    let elsewhere = kit.folder("elsewhere");
    let path: Vec<PathBuf> = roots.iter().map(|r| copy.join(r)).collect();
    for file in resolved(&env.python, &elsewhere, &path, &["alpha", "beta", "gamma"]) {
        assert!(
            file.starts_with(copy.to_str().unwrap()),
            "{file} is not in the copy"
        );
    }
    // Planted: with only `.` and `src`, the nested package is the live one.
    let path = vec![copy.clone(), copy.join("src")];
    let files = resolved(&env.python, &elsewhere, &path, &["gamma"]);
    assert!(files[0].starts_with(root.to_str().unwrap()), "{}", files[0]);
}

#[test]
fn probe_runs_through_a_shim_without_pip_and_refuses_outside_editables() {
    let kit = Kit::new();
    let (root, env) = fixture(&kit);
    // A shim interpreter, as pyenv or uv put on PATH, with no pip anywhere.
    let shim_dir = kit.folder("shim");
    let shim = write(
        &shim_dir,
        "python",
        &format!("#!/bin/sh\nexec '{}' \"$@\"\n", env.python.display()),
    );
    std::fs::set_permissions(&shim, std::fs::Permissions::from_mode(0o755)).unwrap();
    let marker = kit.path().join("pip-ran");
    let pip = write(
        &shim_dir,
        "pip",
        &format!("#!/bin/sh\ntouch '{}'\n", marker.display()),
    );
    std::fs::set_permissions(&pip, std::fs::Permissions::from_mode(0o755)).unwrap();
    let through_shim = probe(&shim, &root, &[]).unwrap();
    let direct = probe(&env.python, &root, &[]).unwrap();
    assert_eq!(through_shim.id, direct.id);
    assert!(!marker.exists());
    // Both interpreters are recorded with the id.
    assert_eq!(direct.python_paths.len(), 2);

    // An editable package from outside the project.
    let outside = kit.folder("elsewhere/zeta/src/zeta");
    write(&outside, "__init__.py", "");
    write(
        &env.site,
        "zeta.pth",
        &format!("{}\n", outside.parent().unwrap().display()),
    );
    dist(
        &env.site,
        "zeta",
        "0.1",
        editable_url(&kit.path().join("elsewhere/zeta")),
        &["zeta.pth"],
    );
    let err = format!("{:#}", probe(&env.python, &root, &[]).unwrap_err());
    assert!(err.contains("zeta is installed editable from"), "{err}");
    assert!(err.contains("allow_editable"), "{err}");
    let allowed = probe(&env.python, &root, &["Zeta".to_string()]).unwrap();
    let before = find(&allowed, "zeta").source.clone().unwrap();
    write(&outside, "__init__.py", "changed = True\n");
    let after = probe(&env.python, &root, &["zeta".to_string()]).unwrap();
    assert_ne!(find(&after, "zeta").source.clone().unwrap(), before);
    assert_eq!(
        import_roots(&after, &root).len(),
        4,
        "zeta's folder is not the project's"
    );
}

#[test]
fn verify_sorts_changed_from_added_and_sees_a_local_rebuild() {
    let kit = Kit::new();
    let (root, env) = fixture(&kit);
    let snap = probe(&env.python, &root, &[]).unwrap();
    assert_eq!(verify(&snap.id).unwrap(), EnvCheck::default());

    remove_dist(&env.site, "delta", "2.0");
    dist(&env.site, "delta", "2.1", None, &["delta/__init__.py"]);
    remove_dist(&env.site, "gamma", "0.3.0");
    dist(&env.site, "omega", "1.0", None, &[]);
    let check = verify(&snap.id).unwrap();
    assert_eq!(
        check.changed,
        ["delta 2.0 -> 2.1", "gamma 0.3.0 -> (removed)"]
    );
    assert_eq!(check.added, ["omega 1.0"]);

    // A package from a local path rebuilt at the same version: another id.
    write(&env.site, "eps/__init__.py", "BUILD = 2\n");
    let check = verify(&snap.id).unwrap();
    assert!(
        check
            .changed
            .contains(&"eps 0.1.0 -> 0.1.0 (its files changed)".to_string()),
        "{check:?}"
    );
    let rebuilt = probe(&env.python, &root, &[]).unwrap();
    assert_ne!(rebuilt.id, snap.id);

    let err = format!(
        "{:#}",
        interpreter(&format!("sha256:{}", "0".repeat(64))).unwrap_err()
    );
    assert!(err.contains("is not recorded"), "{err}");
}

#[test]
fn lock_differences_compares_versions_only_and_starts_no_uv() {
    let mut kit = Kit::new();
    let shim = kit.folder("bin");
    let marker = kit.path().join("uv-ran");
    let uv = write(
        &shim,
        "uv",
        &format!("#!/bin/sh\ntouch '{}'\n", marker.display()),
    );
    std::fs::set_permissions(&uv, std::fs::Permissions::from_mode(0o755)).unwrap();
    kit.set("PATH", Some(shim.clone().into_os_string()));

    let env = EnvSnapshot::new(
        "3.12.3",
        "cpython-312-linux-x86_64",
        vec![
            PackageRef::new("numpy", "2.1.0"),
            PackageRef::new("torch", "2.9.0"),
            PackageRef::new("extra-only-here", "1.0"),
            PackageRef::new("multi", "1.5"),
        ],
    );
    let lock = write(
        &kit.path(),
        "uv.lock",
        "version = 1\n\
         [[package]]\nname = \"numpy\"\nversion = \"2.1.0\"\n\
         [[package]]\nname = \"torch\"\nversion = \"2.10.0\"\n\
         [[package]]\nname = \"missing-here\"\nversion = \"0.1\"\n\
         [[package]]\nname = \"Multi\"\nversion = \"1.0\"\n\
         [[package]]\nname = \"multi\"\nversion = \"1.5\"\n",
    );
    assert_eq!(
        lock_differences(&env, &lock).unwrap(),
        ["torch 2.9.0 is installed; uv.lock has 2.10.0"]
    );
    let other = write(&kit.path(), "poetry.lock", "anything");
    assert!(lock_differences(&env, &other).unwrap().is_empty());
    assert!(!marker.exists(), "lock_differences started uv");
}
