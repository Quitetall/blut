// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Tests of code snapshots. They live beside the module because the snapshot
//! module is crate-private (src/lib.rs is frozen), so an integration test in
//! tests/ cannot reach it.

use std::ffi::OsString;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime};

use super::*;

/// Holds the crate's environment lock and points the snapshot store into a
/// temporary folder for the test's life.
pub(crate) struct Kit {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Kit {
    pub(crate) fn new() -> Self {
        let lock = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let mut kit = Self {
            dir,
            saved: Vec::new(),
            _lock: lock,
        };
        let store = kit.path().join("store");
        kit.set("BLUT_CODE_DIR", Some(store.into_os_string()));
        kit
    }

    /// Set an environment variable until the kit is dropped.
    pub(crate) fn set(&mut self, key: &'static str, value: Option<OsString>) {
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

    pub(crate) fn path(&self) -> PathBuf {
        self.dir.path().canonicalize().unwrap()
    }

    pub(crate) fn store(&self) -> PathBuf {
        self.path().join("store")
    }

    /// A new empty folder.
    pub(crate) fn folder(&self, name: &str) -> PathBuf {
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

pub(crate) fn write(root: &Path, rel: &str, text: &str) -> PathBuf {
    let path = root.join(rel);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, text).unwrap();
    path
}

/// A git command for setting up fixtures: no GIT_* of the caller, a test
/// identity, no hooks.
fn fixture_git(dir: &Path, args: &[&str]) {
    let mut cmd = git(dir);
    cmd.args([
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "init.defaultBranch=main",
    ])
    .args(args);
    let out = run_bounded(&mut cmd, CALL_TIMEOUT, "git").unwrap();
    assert!(
        out.status.success(),
        "git {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn git_repo(dir: &Path) {
    fixture_git(dir, &["init", "-q"]);
}

fn commit_all(dir: &Path) {
    fixture_git(dir, &["add", "-A"]);
    fixture_git(dir, &["commit", "-q", "-m", "fixture"]);
}

fn paths(s: &CodeSnapshot) -> Vec<&str> {
    s.files.iter().map(|f| f.path.as_str()).collect()
}

fn sha(bytes: &[u8]) -> String {
    faster_hex::hex_string(&Sha256::digest(bytes))
}

fn file<'a>(s: &'a CodeSnapshot, path: &str) -> &'a CodeFile {
    s.files.iter().find(|f| f.path == path).unwrap()
}

#[test]
fn git_listing_tracked_edited_untracked_not_ignored() {
    let kit = Kit::new();
    let repo = kit.folder("repo");
    git_repo(&repo);
    write(&repo, ".gitignore", "ignored.txt\nout/\n");
    write(&repo, "train.py", "print('v1')\n");
    write(&repo, "lib/util.py", "x = 1\n");
    write(&repo, "gone.py", "deleted later\n");
    commit_all(&repo);
    write(&repo, "train.py", "print('v2, not committed')\n");
    write(&repo, "new.py", "untracked\n");
    write(&repo, "ignored.txt", "ignored\n");
    write(&repo, "out/model.pt", "ignored\n");
    std::fs::remove_file(repo.join("gone.py")).unwrap();

    let index = repo.join(".git/index");
    let before = (
        std::fs::read(&index).unwrap(),
        std::fs::metadata(&index).unwrap().modified().unwrap(),
    );
    let snap = take(&repo, &CodeRules::default()).unwrap();
    let after = (
        std::fs::read(&index).unwrap(),
        std::fs::metadata(&index).unwrap().modified().unwrap(),
    );
    assert_eq!(before, after, "taking a snapshot must not touch the index");

    assert_eq!(
        paths(&snap),
        [".gitignore", "lib/util.py", "new.py", "train.py"]
    );
    assert_eq!(
        file(&snap, "train.py").sha256,
        sha(b"print('v2, not committed')\n")
    );
    let origin = snap.origin.as_ref().unwrap();
    assert!(origin.dirty);
    assert_eq!(origin.branch.as_deref(), Some("main"));
    assert_eq!(origin.commit.as_ref().map(String::len), Some(40));

    // The store holds a read-only copy and its manifest; open() finds it.
    let (opened, tree) = open(&snap.id).unwrap();
    assert_eq!(opened.files, snap.files);
    assert_eq!(
        std::fs::read_to_string(tree.join("train.py")).unwrap(),
        "print('v2, not committed')\n"
    );
    let mode = std::fs::metadata(tree.join("train.py"))
        .unwrap()
        .permissions()
        .mode();
    assert_eq!(mode & 0o222, 0, "the stored tree is read-only");
    let store_mode = std::fs::metadata(kit.store()).unwrap().permissions().mode();
    assert_eq!(store_mode & 0o777, 0o700);

    // The same files in another folder, without git, give the same id.
    let copy = kit.folder("copy");
    for f in &snap.files {
        let text = std::fs::read(repo.join(&f.path)).unwrap();
        std::fs::create_dir_all(copy.join(&f.path).parent().unwrap()).unwrap();
        std::fs::write(copy.join(&f.path), text).unwrap();
    }
    let again = take(&copy, &CodeRules::default()).unwrap();
    assert_eq!(again.id, snap.id);
    assert_eq!(again.origin.as_ref().unwrap().commit, None);
}

#[test]
fn compiled_modules_under_import_roots_and_default_excludes() {
    let kit = Kit::new();
    let repo = kit.folder("repo");
    git_repo(&repo);
    write(&repo, ".gitignore", "*.so\n");
    write(
        &repo,
        "libs/a/src/pkg/__init__.py",
        "from . import _native\n",
    );
    write(&repo, "libs/a/src/pkg/_native.abi3.so", "compiled\n");
    write(&repo, "other/_stray.abi3.so", "compiled elsewhere\n");
    // Under the root, which is an import folder too, but not in a package.
    write(&repo, "target/release/libbuild.so", "a build output\n");
    write(&repo, ".venv/lib/torch/_C.so", "an environment\n");
    commit_all(&repo);
    let rules = CodeRules {
        import_roots: vec![".".into(), "libs/a/src".into()],
        ..CodeRules::default()
    };
    let snap = take(&repo, &rules).unwrap();
    assert_eq!(
        paths(&snap),
        [
            ".gitignore",
            "libs/a/src/pkg/__init__.py",
            "libs/a/src/pkg/_native.abi3.so"
        ]
    );
    assert_eq!(file(&snap, "libs/a/src/pkg/_native.abi3.so").mode, 0o644);

    // Without git: declared data (passed as `exclude`), the experiment's own
    // folder, *.md and notebooks are left out; tool folders are skipped.
    let plain = kit.folder("plain");
    write(&plain, "train.py", "x\n");
    write(&plain, "data/train.npz", "data\n");
    write(&plain, "README.md", "readme\n");
    write(&plain, "explore.ipynb", "{}\n");
    write(&plain, "exp/digits/experiment.toml", "[x]\n");
    write(&plain, "exp/digits/arms/conv.toml", "[x]\n");
    write(&plain, ".venv/lib/site.py", "x\n");
    write(&plain, "__pycache__/train.cpython-312.pyc", "x\n");
    let run = write(&plain, "run.sh", "#!/bin/sh\n");
    std::fs::set_permissions(&run, std::fs::Permissions::from_mode(0o750)).unwrap();
    let snap = take(
        &plain,
        &CodeRules {
            exclude: vec!["data/train.npz".into()],
            ..CodeRules::default()
        },
    )
    .unwrap();
    assert_eq!(paths(&snap), ["run.sh", "train.py"]);
    assert_eq!(file(&snap, "run.sh").mode, 0o755);
    assert_eq!(snap.origin.as_ref().unwrap().commit, None);
}

#[test]
fn listing_never_runs_the_repositorys_fsmonitor() {
    let kit = Kit::new();
    let repo = kit.folder("repo");
    git_repo(&repo);
    write(&repo, "a.py", "x\n");
    commit_all(&repo);
    write(&repo, "b.py", "edited\n");
    let marker = kit.path().join("fsmonitor-ran");
    let hook = write(
        &kit.path(),
        "hook.sh",
        &format!("#!/bin/sh\ntouch '{}'\nexit 1\n", marker.display()),
    );
    std::fs::set_permissions(&hook, std::fs::Permissions::from_mode(0o755)).unwrap();
    fixture_git(&repo, &["config", "core.fsmonitor", hook.to_str().unwrap()]);

    take(&repo, &CodeRules::default()).unwrap();
    assert!(!marker.exists(), "take() ran the repository's fsmonitor");

    // Planted: the same listing without the override runs it.
    for args in [&["ls-files"][..], &["status", "--porcelain"][..]] {
        let mut plain = Command::new("git");
        for (key, _) in std::env::vars_os() {
            if key.to_string_lossy().starts_with("GIT_") {
                plain.env_remove(key);
            }
        }
        plain.current_dir(&repo).args(args);
        run_bounded(&mut plain, CALL_TIMEOUT, "git").unwrap();
    }
    assert!(marker.exists(), "the planted fsmonitor hook never ran");
}

#[test]
fn a_file_changed_during_the_copy_is_retried_once_then_refused() {
    let kit = Kit::new();
    let root = kit.folder("p");
    let target = write(&root, "train.py", "v1\n");
    write(&root, "other.py", "x\n");

    // Changed once: the retry copies the new content.
    let mut left = 1;
    let t = target.clone();
    AFTER_READ.with(|h| {
        *h.borrow_mut() = Some(Box::new(move |path: &Path| {
            if path == t && left > 0 {
                left -= 1;
                std::fs::write(path, "v2 with more bytes\n").unwrap();
            }
        }))
    });
    let snap = take(&root, &CodeRules::default());
    AFTER_READ.with(|h| *h.borrow_mut() = None);
    let snap = snap.unwrap();
    assert_eq!(file(&snap, "train.py").sha256, sha(b"v2 with more bytes\n"));

    // Changed every time: refused, naming the file.
    let t = target.clone();
    let mut n = 0;
    AFTER_READ.with(|h| {
        *h.borrow_mut() = Some(Box::new(move |path: &Path| {
            if path == t {
                n += 1;
                std::fs::write(path, "x".repeat(n)).unwrap();
            }
        }))
    });
    let err = take(&root, &CodeRules::default());
    AFTER_READ.with(|h| *h.borrow_mut() = None);
    let err = format!("{:#}", err.unwrap_err());
    assert!(
        err.contains("train.py changed while it was copied, twice"),
        "{err}"
    );
    // Nothing half-written is left in the store.
    let leftovers: Vec<_> = std::fs::read_dir(kit.store())
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with(".tmp-"))
        .collect();
    assert!(leftovers.is_empty());
}

fn refusal(root: &Path, rules: &CodeRules) -> String {
    format!("{:#}", take(root, rules).unwrap_err())
}

#[test]
fn limits_links_nested_repositories_and_secrets_are_refused_with_the_fix() {
    let kit = Kit::new();
    let sparse = |root: &Path, rel: &str, bytes: u64| {
        let path = root.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::File::create(&path)
            .unwrap()
            .set_len(bytes)
            .unwrap();
    };

    // One file over 16 MiB.
    let big = kit.folder("big");
    write(&big, "train.py", "x\n");
    sparse(&big, "weights/base.bin", 17 << 20);
    let err = refusal(&big, &CodeRules::default());
    assert!(err.contains("weights/base.bin (17.0 MiB)"), "{err}");
    assert!(err.contains("exclude = [\"weights/base.bin\"]"), "{err}");
    // `include` admits a 20 MiB binary.
    std::fs::remove_file(big.join("weights/base.bin")).unwrap();
    sparse(&big, "weights/base.bin", 20 << 20);
    let snap = take(
        &big,
        &CodeRules {
            include: vec!["weights/base.bin".into()],
            ..CodeRules::default()
        },
    )
    .unwrap();
    assert_eq!(file(&snap, "weights/base.bin").bytes, 20 << 20);

    // Over 256 MiB in total: the five largest are named.
    let many = kit.folder("many");
    for i in 0..17 {
        sparse(&many, &format!("shard{i:02}.bin"), (16 << 20) - i);
    }
    let err = refusal(&many, &CodeRules::default());
    assert!(err.contains("over the limit of 256 MiB"), "{err}");
    assert!(err.contains("shard00.bin"), "{err}");
    assert!(err.contains("shard04.bin"), "{err}");
    assert!(!err.contains("shard05.bin"), "{err}");

    // A link that leaves the root.
    let linked = kit.folder("linked");
    let outside = write(&kit.path(), "outside/data.npz", "x\n");
    std::os::unix::fs::symlink(&outside, linked.join("data.npz")).unwrap();
    let err = refusal(&linked, &CodeRules::default());
    assert!(err.contains("data.npz links to"), "{err}");
    assert!(err.contains("List that path in `data`"), "{err}");
    // A link inside the root is stored as a link.
    std::fs::remove_file(linked.join("data.npz")).unwrap();
    write(&linked, "real.py", "x\n");
    std::os::unix::fs::symlink("real.py", linked.join("alias.py")).unwrap();
    let snap = take(&linked, &CodeRules::default()).unwrap();
    assert_eq!(file(&snap, "alias.py").link.as_deref(), Some("real.py"));

    // Another repository inside the project, with and without git outside.
    let outer = kit.folder("outer");
    git_repo(&outer);
    write(&outer, "a.py", "x\n");
    let inner = kit.folder("outer/vendor/lib");
    git_repo(&inner);
    write(&inner, "b.py", "x\n");
    let err = refusal(&outer, &CodeRules::default());
    assert!(
        err.contains("vendor/lib is another git repository"),
        "{err}"
    );
    assert!(err.contains("submodule"), "{err}");
    let snap = take(
        &outer,
        &CodeRules {
            exclude: vec!["vendor".into()],
            ..CodeRules::default()
        },
    )
    .unwrap();
    assert_eq!(paths(&snap), ["a.py"]);
    let plain = kit.folder("plain");
    write(&plain, "a.py", "x\n");
    git_repo(&kit.folder("plain/nested"));
    let err = refusal(&plain, &CodeRules::default());
    assert!(err.contains("nested is another git repository"), "{err}");

    // An untracked .env and a PEM key.
    let secret = kit.folder("secret");
    git_repo(&secret);
    write(&secret, "train.py", "x\n");
    commit_all(&secret);
    write(&secret, ".env", "TOKEN=x\n");
    let err = refusal(&secret, &CodeRules::default());
    assert!(err.contains("refusing to copy .env"), "{err}");
    assert!(err.contains(".gitignore"), "{err}");
    std::fs::remove_file(secret.join(".env")).unwrap();
    write(
        &secret,
        "notes.txt",
        "-----BEGIN OPENSSH PRIVATE KEY-----\nabc\n-----END OPENSSH PRIVATE KEY-----\n",
    );
    let err = refusal(&secret, &CodeRules::default());
    assert!(err.contains("notes.txt"), "{err}");
    assert!(err.contains("holds a private key"), "{err}");
    // Naming it in `include` admits it; a tracked one is only a warning.
    take(
        &secret,
        &CodeRules {
            include: vec!["notes.txt".into()],
            ..CodeRules::default()
        },
    )
    .unwrap();
    commit_all(&secret);
    write(&secret, ".env.example", "TOKEN=\n");
    fixture_git(&secret, &["add", ".env.example"]);
    let snap = take(&secret, &CodeRules::default()).unwrap();
    assert!(paths(&snap).contains(&".env.example"));
    assert!(paths(&snap).contains(&"notes.txt"));
}

#[test]
fn materialize_checks_digests_and_is_independent_of_the_source() {
    let kit = Kit::new();
    let root = kit.folder("p");
    write(&root, "train.py", "print('original')\n");
    write(&root, "pkg/m.py", "y = 2\n");
    std::os::unix::fs::symlink("train.py", root.join("link.py")).unwrap();
    let snap = take(&root, &CodeRules::default()).unwrap();

    // Editing the source after take() changes nothing materialized.
    write(&root, "train.py", "print('edited later')\n");
    let dest = kit.path().join("run1");
    materialize(&snap.id, &dest).unwrap();
    assert_eq!(
        std::fs::read_to_string(dest.join("train.py")).unwrap(),
        "print('original')\n"
    );
    assert_eq!(
        std::fs::read_link(dest.join("link.py")).unwrap(),
        PathBuf::from("train.py")
    );
    // The copy is writable, so a run can use it as its working folder.
    assert_eq!(
        std::fs::metadata(dest.join("pkg/m.py"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o644
    );
    let err = format!("{:#}", materialize(&snap.id, &dest).unwrap_err());
    assert!(err.contains("is not empty"), "{err}");

    // One flipped byte in the store is caught.
    let (_, tree) = open(&snap.id).unwrap();
    let stored = tree.join("pkg/m.py");
    std::fs::set_permissions(&stored, std::fs::Permissions::from_mode(0o644)).unwrap();
    let mut bytes = std::fs::read(&stored).unwrap();
    bytes[0] ^= 1;
    std::fs::write(&stored, bytes).unwrap();
    let err = format!(
        "{:#}",
        materialize(&snap.id, &kit.path().join("run2")).unwrap_err()
    );
    assert!(err.contains("pkg/m.py in code snapshot"), "{err}");
    assert!(err.contains("does not match its digest"), "{err}");

    // A manifest that does not match its id is refused.
    let manifest = tree.parent().unwrap().join("manifest.json");
    std::fs::set_permissions(&manifest, std::fs::Permissions::from_mode(0o644)).unwrap();
    let text = std::fs::read_to_string(&manifest)
        .unwrap()
        .replace("pkg/m.py", "pkg/n.py");
    std::fs::write(&manifest, text).unwrap();
    let err = format!("{:#}", open(&snap.id).unwrap_err());
    assert!(err.contains("does not match the id"), "{err}");
    assert!(open("sha256:../../etc").is_err());
}

#[test]
fn diff_counts_lines_and_binary_sizes() {
    let kit = Kit::new();
    let root = kit.folder("p");
    write(&root, "train.py", "a\nb\nc\nd\n");
    write(&root, "gone.py", "x\n");
    write(&root, "same.py", "same\n");
    write(&root, "blob.bin", "\0\0\0\0");
    let first = take(&root, &CodeRules::default()).unwrap();
    write(&root, "train.py", "a\nB\nc\nd\ne\nf\n");
    std::fs::remove_file(root.join("gone.py")).unwrap();
    write(&root, "new.py", "n\n");
    write(&root, "blob.bin", "\0\0\0\0\0\0");
    let second = take(&root, &CodeRules::default()).unwrap();
    assert_eq!(
        diff(&first.id, &second.id).unwrap(),
        [
            (
                "blob.bin".to_string(),
                FileChange::Changed { plus: 6, minus: 4 }
            ),
            ("gone.py".to_string(), FileChange::Removed),
            ("new.py".to_string(), FileChange::Added),
            (
                "train.py".to_string(),
                FileChange::Changed { plus: 3, minus: 1 }
            ),
        ]
    );
    assert!(diff(&first.id, &first.id).unwrap().is_empty());
}

#[test]
fn prune_keeps_protected_and_recent_snapshots() {
    let kit = Kit::new();
    let root = kit.folder("p");
    let mut ids = Vec::new();
    for i in 0..3 {
        write(&root, "train.py", &format!("v{i}\n"));
        ids.push(take(&root, &CodeRules::default()).unwrap().id);
    }
    let age = |id: &str, days: u64| {
        let manifest = kit.store().join(hex_of(id).unwrap()).join("manifest.json");
        let then = SystemTime::now() - Duration::from_secs(days * 86_400);
        std::fs::File::open(&manifest)
            .unwrap()
            .set_times(std::fs::FileTimes::new().set_modified(then))
            .unwrap();
    };
    age(&ids[0], 40); // old and protected
    age(&ids[1], 40); // old and unused
    // ids[2] is recent.
    let keep: HashSet<String> = [ids[0].clone()].into();
    let freed = prune_unprotected(&keep, Duration::from_secs(30 * 86_400)).unwrap();
    assert!(freed > 0);
    assert!(open(&ids[0]).is_ok());
    assert!(open(&ids[1]).is_err());
    assert!(open(&ids[2]).is_ok());
    assert_eq!(
        prune_unprotected(&keep, Duration::from_secs(30 * 86_400)).unwrap(),
        0
    );
}

#[test]
fn patterns() {
    assert!(matches("data", "data/train.npz"));
    assert!(matches("data/", "data/x/y"));
    assert!(matches("*.md", "docs/a.md"));
    assert!(matches("weights/*.bin", "weights/a.bin"));
    assert!(!matches("weights/*.bin", "other/weights/a.bin"));
    assert!(matches("**/cache", "a/b/cache/x"));
    assert!(!matches("dat", "data/train.npz"));
    assert!(matches("./train.py", "train.py"));
}

/// Host check, run by hand: snapshot each folder in `BLUT_SNAPSHOT_HOST_ROOTS`
/// (separated by `:`) into a scratch store and print its size and time. With
/// `BLUT_SNAPSHOT_HOST_PYTHON`, the first folder's environment is probed too
/// and its import folders printed.
#[test]
#[ignore = "host check: reads real projects named in BLUT_SNAPSHOT_HOST_ROOTS"]
fn host_snapshot_of_real_projects() {
    let roots = std::env::var("BLUT_SNAPSHOT_HOST_ROOTS").expect("BLUT_SNAPSHOT_HOST_ROOTS");
    let python = std::env::var_os("BLUT_SNAPSHOT_HOST_PYTHON").map(PathBuf::from);
    let _kit = Kit::new();
    for (i, root) in roots.split(':').enumerate() {
        let root = Path::new(root);
        let mut rules = CodeRules::default();
        if let (0, Some(python)) = (i, &python) {
            let env = crate::snapshot::env::probe(python, root, &[]).unwrap();
            rules.import_roots = crate::snapshot::env::import_roots(&env, root);
            println!(
                "{}: environment {} ({} packages), import_roots {:?}",
                root.display(),
                env.id,
                env.packages.len(),
                rules.import_roots
            );
        }
        let started = std::time::Instant::now();
        let snap = take(root, &rules).unwrap();
        println!(
            "{}: {} files, {} in {:.2} s, id {}, commit {:?}, dirty {}",
            root.display(),
            snap.files.len(),
            mib(snap.bytes),
            started.elapsed().as_secs_f64(),
            snap.id,
            snap.origin.as_ref().and_then(|o| o.commit.clone()),
            snap.origin.as_ref().is_some_and(|o| o.dirty),
        );
    }
}
