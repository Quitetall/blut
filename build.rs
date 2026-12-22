//! Build-time git stamp for the blut binary.
//!
//! Embeds the source tree's commit + dirty flag at compile time so the
//! running binary can (a) report exactly which commit it was built from
//! (`blut --version`) and, for opted-in local builds, (b) WARN at startup if
//! the source tree has since
//! moved past it — the "git pull, forgot to rebuild/reinstall, silently ran the
//! stale binary" trap (the in_ch fix needed `cargo install --force` to go live,
//! and a human who just `git pull`s would not have noticed). The runtime stale
//! check (cli.rs `warn_if_stale_binary`) compares the EMBEDDED hash here to the
//! source tree's LIVE HEAD; this script only stamps the embedded values.
//!
//! Always emits the three vars (falling back to `unknown` / empty) so the
//! `env!` reads in cli.rs compile even with no git / a tarball build.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let manifest = env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| ".".into());

    // Run a git subcommand inside the crate's source dir. `None` on any failure
    // (git absent, not a repo, non-zero exit, empty output) — a tarball build
    // or a CI sandbox without git degrades to `unknown`, never a build break.
    let git = |args: &[&str]| -> Option<String> {
        let mut full = vec!["-C", manifest.as_str()];
        full.extend_from_slice(args);
        let out = Command::new("git").args(&full).output().ok()?;
        if !out.status.success() {
            return None;
        }
        let s = String::from_utf8(out.stdout).ok()?.trim().to_string();
        (!s.is_empty()).then_some(s)
    };

    let hash = git(&["rev-parse", "--short=12", "HEAD"]).unwrap_or_else(|| "unknown".into());
    // Dirty = uncommitted changes to TRACKED files (ignore untracked so a fresh
    // build artifact or a new-but-unstaged scratch file does not flip the flag).
    let dirty = git(&["status", "--porcelain", "--untracked-files=no"])
        .map(|s| !s.is_empty())
        .unwrap_or(false);

    // Compose the display version here (folding in the dirty marker) so the flag
    // is actually CONSUMED — `--version` shows e.g. `0.1.0+a1b2c3d4e5f6` or
    // `…-dirty` for a non-reproducible build. BLUT_GIT_HASH stays separate
    // because the runtime stale check compares it to the live HEAD (no marker).
    let pkg = env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0".into());
    let version = format!("{pkg}+{hash}{}", if dirty { "-dirty" } else { "" });

    // Absolute build paths are private host data and make registry artifacts
    // less reproducible. Local path installs may explicitly opt into the
    // stale-source probe; crates.io and ordinary source builds embed no path.
    println!("cargo:rerun-if-env-changed=BLUT_EMBED_SRC_DIR");
    let embedded_src = match env::var("BLUT_EMBED_SRC_DIR").as_deref() {
        Ok("1") => manifest.as_str(),
        _ => "",
    };
    println!("cargo:rustc-env=BLUT_GIT_HASH={hash}");
    // The cache key folds this (framework::code_identity): a build with
    // uncommitted changes must not share cache entries with the clean build of
    // the same commit, nor with a build of other uncommitted changes. Empty
    // when the tree is clean or there is no git.
    let dirty_digest = dirty_digest(&manifest, IDENTITY_SCOPE).unwrap_or_default();
    println!("cargo:rustc-env=BLUT_GIT_DIRTY={dirty_digest}");
    println!("cargo:rustc-env=BLUT_VERSION={version}");
    println!("cargo:rustc-env=BLUT_SRC_DIR={embedded_src}");

    // Re-stamp the embedded hash when HEAD moves (a new commit / checkout).
    // Resolve the REAL HEAD + index paths via `git rev-parse --git-path` so this
    // works for a SUBMODULE or worktree (where `.git` is a file pointer, not a
    // dir) — blut is a submodule, so a naive `.git/HEAD` would never exist.
    let resolve = |p: String| {
        let path = PathBuf::from(p);
        if path.is_absolute() {
            path
        } else {
            PathBuf::from(&manifest).join(path)
        }
    };
    let watch = |path: &Path| println!("cargo:rerun-if-changed={}", path.display());
    // Only paths that exist, as for IDENTITY_SCOPE below: Cargo counts a
    // missing rerun-if-changed path as changed on EVERY build, so this script
    // re-ran and the crate, and everything linking it, recompiled on every
    // cargo command. A fresh or shallow clone has no `packed-refs` (every CI
    // checkout: each cargo step rebuilt the engine), a repository without
    // reflogs has no `logs/HEAD`. Skipping them misses no HEAD move: every
    // move writes HEAD or a loose branch ref, and a branch with no loose ref
    // is watched through its directory below.
    let watch_existing = |rel: Option<String>| {
        if let Some(abs) = rel.map(resolve)
            && abs.exists()
        {
            watch(&abs);
        }
    };
    // Re-stamp on any HEAD movement. SUBTLE (the stamp-lag bug): a `git commit`
    // on the current branch does NOT change HEAD's content — it stays
    // `ref: refs/heads/<branch>`; the commit rewrites the BRANCH ref + appends
    // the reflog. So watching HEAD alone catches only branch SWITCHES, not
    // commits, and the embedded hash silently lags the source. Watch every file
    // a HEAD movement can touch, resolved via `git rev-parse --git-path`
    // (submodule/worktree-correct, where `.git` is a file pointer):
    //   * HEAD                — a branch switch / detached-HEAD move
    //   * refs/heads/<branch> — a commit on the current branch (LOOSE ref)
    //   * packed-refs         — a commit when that branch ref is PACKED
    //   * logs/HEAD           — the reflog appends on EVERY HEAD move (the
    //                           belt-and-suspenders catch-all when enabled)
    // Over-triggering (e.g. a `git gc` repack) only re-stamps harmlessly; the
    // goal is to never MISS a move. Deliberately NOT watching `index`: staging
    // (`git add`) would recompile the crate on every staged change, and the
    // reflog already does not move on a bare `git add` (only on ref updates).
    // Also watch build.rs itself — emitting any rerun-if-changed overrides
    // cargo's default "re-run when the script changes".
    println!("cargo:rerun-if-changed=build.rs");
    // The dirty digest covers these paths, so an edit to any of them must
    // re-run this script. Only paths that exist: a packaged (crates.io) build
    // has no `crates/`, and a missing path would re-run the script every time.
    for rel in IDENTITY_SCOPE {
        let p = Path::new(&manifest).join(rel);
        if p.exists() {
            println!("cargo:rerun-if-changed={}", p.display());
        }
    }
    watch_existing(git(&["rev-parse", "--git-path", "HEAD"]));
    watch_existing(git(&["rev-parse", "--git-path", "logs/HEAD"]));
    watch_existing(git(&["rev-parse", "--git-path", "packed-refs"]));
    // The loose branch ref HEAD points at (None on a detached HEAD — the HEAD
    // watch above covers that case). `symbolic-ref --quiet` prints the full ref
    // name (`refs/heads/<branch>`) or exits non-zero ⇒ git() returns None.
    if let Some(branch_ref) = git(&["symbolic-ref", "--quiet", "HEAD"]) {
        match git(&["rev-parse", "--git-path", branch_ref.as_str()]).map(resolve) {
            Some(loose) if loose.exists() => watch(&loose),
            // A packed branch has no loose ref until the next commit writes
            // one; watch the directory that commit writes it under.
            _ => watch_existing(git(&["rev-parse", "--git-path", "refs/heads"])),
        }
    }
}

/// The source the engine's dirty digest covers: everything compiled into the
/// library, including the path dependency `blut-types` and the script
/// `launcher.rs` embeds with `include_str!`.
const IDENTITY_SCOPE: &[&str] = &[
    "src",
    "crates/blut-types",
    "scripts/run_contained.sh",
    "build.rs",
    "Cargo.toml",
    "Cargo.lock",
];

/// A git object id over the uncommitted state of `scope`: the binary diff of
/// tracked files against HEAD plus the path and content id of every untracked,
/// non-ignored file. Equal digests mean the same uncommitted changes. `None`
/// when the scope is clean or git cannot say.
fn dirty_digest(dir: &str, scope: &[&str]) -> Option<String> {
    use std::io::Write;
    use std::process::Stdio;
    let run = |args: &[&str]| -> Option<Vec<u8>> {
        let out = Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .output()
            .ok()?;
        out.status.success().then_some(out.stdout)
    };
    let scoped = |head: &[&'static str]| -> Option<Vec<u8>> {
        let mut args: Vec<&str> = head.to_vec();
        args.push("--");
        args.extend_from_slice(scope);
        run(&args)
    };
    let diff = scoped(&["diff", "HEAD", "--binary"])?;
    let untracked = scoped(&["ls-files", "--others", "--exclude-standard", "-z"])?;
    if diff.is_empty() && untracked.is_empty() {
        return None; // clean
    }
    let mut manifest = diff;
    manifest.extend_from_slice(b"\0untracked\0");
    for path in untracked.split(|b| *b == 0).filter(|p| !p.is_empty()) {
        let path = String::from_utf8_lossy(path).into_owned();
        let blob = run(&["hash-object", "--", path.as_str()])?;
        manifest.extend_from_slice(path.as_bytes());
        manifest.push(0);
        manifest.extend_from_slice(&blob);
    }
    let mut child = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(["hash-object", "--stdin"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .ok()?;
    child.stdin.take()?.write_all(&manifest).ok()?;
    let out = child.wait_with_output().ok()?;
    let id = String::from_utf8(out.stdout).ok()?.trim().to_string();
    (out.status.success() && !id.is_empty()).then_some(id)
}
