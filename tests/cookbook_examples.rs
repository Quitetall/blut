// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The two example cookbooks, examples/cookbooks/{tinyclf,spikes} (package
//! CF-examples, docs/EXPERIMENTS.md §9 "CF-examples"):
//!
//! - `blut cookbook check --run` passes for both;
//! - the line `blut cookbook show <node> --shell` prints writes the declared
//!   outputs in a plain shell (`env -i PATH=/usr/bin:/bin HOME=… sh -c`);
//! - inside BLUT the same nodes give the same bytes;
//! - spikes runs its pinned binary, whatever build the caller's folder holds;
//! - docs/COOKBOOK_FORMAT.md shows each example file byte for byte.
//!
//! Each test copies the examples into a sandbox. The CLI runs in a child
//! process (`cli_child`) with every BLUT state folder in the sandbox and
//! without containment. spikes is built with `cargo build --release
//! --offline --locked` into the sandbox, and the binary is copied where its
//! manifest expects it: BLUT never builds a cookbook. Needs `python3` and
//! `cargo`, both on CI. Each test prints its wall time.
#![cfg(unix)]

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::time::Instant;

use blut::framework::cookbook::Catalog;

const CHILD_ARGS_ENV: &str = "BLUT_COOKBOOK_EXAMPLES_TEST_CLI_ARGS";
const BEGIN: &str = "COOKBOOK-EXAMPLES-CLI-BEGIN";
const END: &str = "COOKBOOK-EXAMPLES-CLI-END";

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        // A build the developer left in the example is not part of it.
        if entry.file_name() == "target" || entry.file_name() == "out" {
            continue;
        }
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), &target).unwrap();
        }
    }
}

fn have_python() -> bool {
    if which::which("python3").is_ok() {
        return true;
    }
    eprintln!("skipped: python3 is not on PATH");
    false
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
}

impl Sandbox {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        for sub in ["home", "jobs", "work", "src", "data"] {
            std::fs::create_dir_all(dir.path().join(sub)).unwrap();
        }
        Self { dir }
    }

    fn root(&self) -> PathBuf {
        self.dir.path().canonicalize().unwrap()
    }

    /// A copy of example `name` at `<root>/src/<name>`; spikes with its
    /// binary built.
    fn example(&self, name: &str) -> PathBuf {
        let to = self.root().join("src").join(name);
        copy_dir(&repo().join("examples/cookbooks").join(name), &to);
        if name == "spikes" {
            let binary = build_spikes(&to, &self.root().join("spikes-target"));
            let at = to.join("target/release/spikes");
            std::fs::create_dir_all(at.parent().unwrap()).unwrap();
            std::fs::copy(binary, &at).unwrap();
        }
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
            ("BLUT_BOOT_ID", "cookbook-examples-boot".into()),
        ]
    }

    /// Run the CLI in a child process, in `<root>/work`.
    fn cli(&self, args: &[&str]) -> Out {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", "cli_child", "--nocapture", "--test-threads=1"])
            .env(CHILD_ARGS_ENV, serde_json::to_string(args).unwrap())
            .current_dir(self.root().join("work"))
            .stdin(std::process::Stdio::null());
        for name in blut::schedule::ENVIRONMENT_ALLOWLIST {
            cmd.env_remove(name);
        }
        for (key, _) in std::env::vars_os() {
            let key = key.to_string_lossy();
            if key.starts_with("BLUT_") && key != CHILD_ARGS_ENV {
                cmd.env_remove(&*key);
            }
        }
        for (key, value) in self.state_env() {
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

    /// The newest job's output `rel` of node `idx`.
    fn job_output(&self, idx: u32, rel: &str) -> Vec<u8> {
        let mut jobs: Vec<String> = std::fs::read_dir(self.root().join("jobs"))
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .filter(|name| !name.starts_with('.'))
            .collect();
        jobs.sort();
        let job = jobs.last().expect("a job");
        let path = self
            .root()
            .join("jobs")
            .join(job)
            .join(format!("stages/{idx}-node/out"))
            .join(rel);
        std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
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
    let result = rt.block_on(blut::cli::run_from(Catalog::new(), args));
    println!("{END}");
    if let Err(error) = result {
        eprintln!("child error: {error:#}");
        std::process::exit(blut::cli::exit_code_of(&error).max(1));
    }
}

/// `cargo build --release --offline --locked` of the spikes copy `dir` into
/// `target`; the binary.
fn build_spikes(dir: &Path, target: &Path) -> PathBuf {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let status = std::process::Command::new(cargo)
        .args(["build", "--release", "--offline", "--locked", "--quiet"])
        .arg("--manifest-path")
        .arg(dir.join("Cargo.toml"))
        .arg("--target-dir")
        .arg(target)
        .env_remove("CARGO_TARGET_DIR")
        .env_remove("CARGO_BUILD_TARGET")
        .status()
        .unwrap();
    assert!(status.success(), "cargo build of spikes failed");
    target.join("release/spikes")
}

/// Run `line` as a plain shell does: no BLUT variable, a short PATH, a
/// fresh HOME. The exit status and stderr.
fn plain_shell(sb: &Sandbox, line: &str) -> (bool, String) {
    let home = sb.root().join("plain-home");
    std::fs::create_dir_all(&home).unwrap();
    let out = std::process::Command::new("/usr/bin/env")
        .args(["-i", "PATH=/usr/bin:/bin"])
        .arg(format!("HOME={}", home.display()))
        .args(["sh", "-c", line])
        .current_dir("/")
        .output()
        .unwrap();
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// The line `blut cookbook show <node> --shell` prints, with `out/` made
/// first: the line writes into `out/` of the cookbook's folder and does not
/// make it (see the PR's follow-ups).
fn shell_line(sb: &Sandbox, node: &str) -> String {
    let out = sb.cli(&["cookbook", "show", node, "--shell"]);
    out.ok();
    let line = out.stdout.trim().to_string();
    let (cd, rest) = line.split_once(" && ").expect("cd FOLDER && …");
    assert!(cd.starts_with("cd "), "{line}");
    format!("{cd} && mkdir -p out && {rest}")
}

// ── check --run ─────────────────────────────────────────────────────

#[test]
fn both_examples_pass_cookbook_check_run() {
    if !have_python() {
        return;
    }
    let started = Instant::now();
    let sb = Sandbox::new();
    for (name, nodes) in [
        ("tinyclf", &["train", "score"][..]),
        ("spikes", &["detect"]),
    ] {
        let dir = sb.example(name);
        let out = sb.cli(&["cookbook", "check", &dir.to_string_lossy(), "--run"]);
        out.ok();
        assert!(
            out.stdout
                .contains("dependencies the library does not depend on blut"),
            "{}",
            out.stdout
        );
        for node in nodes {
            assert!(
                out.stdout.lines().any(|l| l.starts_with("ok")
                    && l.contains(node)
                    && l.contains("runs without BLUT")),
                "{name}.{node}:\n{}",
                out.stdout
            );
        }
    }
    println!(
        "cookbook examples, check --run: {:.1} s",
        started.elapsed().as_secs_f64()
    );
}

/// Planted: a tinyclf node that reads `BLUT_OUT_DIR` without a default is
/// not standalone, by `check --run` and by the printed shell line.
#[test]
fn a_node_that_needs_a_blut_variable_is_not_standalone() {
    if !have_python() {
        return;
    }
    let sb = Sandbox::new();
    let dir = sb.example("tinyclf");
    let init = dir.join("src/tinyclf/__init__.py");
    let text = std::fs::read_to_string(&init).unwrap();
    let doc = "    \"\"\"Fit the CSV file `data` and write the model to the file `model`.\"\"\"\n";
    assert!(text.contains(doc));
    std::fs::write(
        &init,
        text.replace(
            doc,
            &format!("{doc}    import os\n    model = os.path.join(os.environ[\"BLUT_OUT_DIR\"], \"model\")\n"),
        ),
    )
    .unwrap();
    let out = sb.cli(&["cookbook", "check", &dir.to_string_lossy(), "--run"]);
    assert_eq!(out.code, 1, "{}{}", out.stdout, out.stderr);
    assert!(
        out.stdout.contains("train        failed without BLUT"),
        "{}",
        out.stdout
    );
    assert!(out.stdout.contains("BLUT_OUT_DIR"), "{}", out.stdout);

    sb.cli(&["cookbook", "add", &dir.to_string_lossy()]).ok();
    let (ok, stderr) = plain_shell(&sb, &shell_line(&sb, "tinyclf.train"));
    assert!(!ok, "the planted node ran in a plain shell");
    assert!(stderr.contains("BLUT_OUT_DIR"), "{stderr}");
}

// ── the shell line and BLUT give the same bytes ─────────────────────

#[test]
fn tinyclf_gives_the_same_bytes_in_a_plain_shell_and_inside_blut() {
    if !have_python() {
        return;
    }
    let started = Instant::now();
    let sb = Sandbox::new();
    let dir = sb.example("tinyclf");
    sb.cli(&["cookbook", "add", &dir.to_string_lossy()]).ok();

    // The recipe fits with shrink 0.1, then scores that model: the same in a
    // plain shell, with the printed lines.
    let train = shell_line(&sb, "tinyclf.train");
    assert!(train.contains(r#""shrink":0.0"#), "{train}");
    let (ok, stderr) = plain_shell(&sb, &train.replace(r#""shrink":0.0"#, r#""shrink":0.1"#));
    assert!(ok, "{train}\n{stderr}");
    let score = shell_line(&sb, "tinyclf.score");
    assert!(score.contains(r#""model":"samples/model.json""#), "{score}");
    let (ok, stderr) = plain_shell(
        &sb,
        &score.replace(r#""model":"samples/model.json""#, r#""model":"out/model""#),
    );
    assert!(ok, "{score}\n{stderr}");
    let model = std::fs::read(dir.join("out/model")).unwrap();
    let items = std::fs::read(dir.join("out/items")).unwrap();
    assert!(String::from_utf8_lossy(&items).contains("\"accuracy\""));

    sb.cli(&["recipe", "run", "tinyclf.fit_and_score"]).ok();
    assert_eq!(sb.job_output(0, "model"), model);
    assert_eq!(sb.job_output(1, "items"), items);

    // One node with its defaults, as `show --shell` prints it.
    std::fs::remove_dir_all(dir.join("out")).unwrap();
    let (ok, stderr) = plain_shell(&sb, &train);
    assert!(ok, "{train}\n{stderr}");
    let data = dir.join("samples/train.csv");
    sb.cli(&[
        "cookbook",
        "run",
        "tinyclf.train",
        "--in",
        &format!("data={}", data.display()),
    ])
    .ok();
    assert_eq!(
        sb.job_output(0, "model"),
        std::fs::read(dir.join("out/model")).unwrap()
    );
    println!(
        "cookbook examples, tinyclf shell and BLUT: {:.1} s",
        started.elapsed().as_secs_f64()
    );
}

#[test]
fn spikes_gives_the_same_bytes_and_runs_its_pinned_binary() {
    if !have_python() {
        return;
    }
    let started = Instant::now();
    let sb = Sandbox::new();
    let dir = sb.example("spikes");
    sb.cli(&["cookbook", "add", &dir.to_string_lossy()]).ok();

    let line = shell_line(&sb, "spikes.detect");
    let (ok, stderr) = plain_shell(&sb, &line);
    assert!(ok, "{line}\n{stderr}");
    let events = std::fs::read(dir.join("out/events")).unwrap();
    assert!(!events.is_empty(), "no event in the sample signal");

    // Another build of spikes in the caller's folder, and in the folder the
    // cookbook was added from: the pinned binary runs.
    let fake = "#!/bin/sh\necho another build >&2\nexit 3\n";
    for at in [
        sb.root().join("work/target/release/spikes"),
        dir.join("target/release/spikes"),
    ] {
        std::fs::create_dir_all(at.parent().unwrap()).unwrap();
        // Write beside and rename over: a process may still be running the
        // old binary, and writing into it in place fails with ETXTBSY.
        let tmp = at.with_extension("new");
        std::fs::write(&tmp, fake).unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::rename(&tmp, &at).unwrap();
    }
    let signal = dir.join("samples/tiny.f32");
    sb.cli(&[
        "cookbook",
        "run",
        "spikes.detect",
        "--in",
        &format!("signal={}", signal.display()),
    ])
    .ok();
    assert_eq!(sb.job_output(0, "events"), events);
    println!(
        "cookbook examples, spikes shell and BLUT: {:.1} s",
        started.elapsed().as_secs_f64()
    );
}

// ── the format document ─────────────────────────────────────────────

/// Each file docs/COOKBOOK_FORMAT.md shows in its two examples, as
/// `(example, path, text)`: a line `` `path` ``, a blank line, then a fenced
/// block.
fn documented_files() -> Vec<(&'static str, String, String)> {
    let doc = std::fs::read_to_string(repo().join("docs/COOKBOOK_FORMAT.md")).unwrap();
    let mut files = Vec::new();
    for (heading, example) in [
        ("## Example: a Python library", "tinyclf"),
        ("## Example: a compiled Rust program", "spikes"),
    ] {
        let start = doc
            .find(heading)
            .unwrap_or_else(|| panic!("no `{heading}`"));
        let body = &doc[start + heading.len()..];
        let body = &body[..body.find("\n## ").unwrap_or(body.len())];
        let lines: Vec<&str> = body.lines().collect();
        let mut i = 0;
        while i + 2 < lines.len() {
            let named = lines[i]
                .strip_prefix('`')
                .and_then(|l| l.split_once('`'))
                .map(|(path, _)| path.to_string());
            if let Some(path) = named
                && lines[i + 1].is_empty()
                && lines[i + 2].starts_with("```")
            {
                let mut text = String::new();
                let mut j = i + 3;
                while !lines[j].starts_with("```") {
                    text.push_str(lines[j]);
                    text.push('\n');
                    j += 1;
                }
                files.push((example, path, text));
                i = j;
            }
            i += 1;
        }
    }
    files
}

#[test]
fn the_format_document_shows_each_example_file_byte_for_byte() {
    let files = documented_files();
    let paths: Vec<String> = files
        .iter()
        .map(|(example, path, _)| format!("{example}/{path}"))
        .collect();
    assert_eq!(
        paths,
        [
            "tinyclf/pyproject.toml",
            "tinyclf/src/tinyclf/__init__.py",
            "tinyclf/blut-cookbook.toml",
            "spikes/Cargo.toml",
            "spikes/src/lib.rs",
            "spikes/src/main.rs",
            "spikes/blut-cookbook.toml",
        ]
    );
    for (example, path, text) in files {
        let file = repo().join("examples/cookbooks").join(example).join(&path);
        let actual =
            std::fs::read_to_string(&file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
        assert_eq!(
            actual, text,
            "{example}/{path} differs from docs/COOKBOOK_FORMAT.md"
        );
    }
}
