// A relative program that contains a slash runs from the node's `cwd` on
// every backend, not from the folder `blut` was started in (#180). The
// systemd backend makes it absolute before `systemd-run` sees it; the
// backends that start the program themselves pass it on unchanged and the
// child resolves it after changing to `cwd`. The systemd parts are Linux-only,
// like the backend; the bare and rlimit parts run on every unix.
#![cfg(unix)]

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

#[cfg(target_os = "linux")]
use blut::containment::Availability;
use blut::containment::bare::Bare;
use blut::containment::rlimit::RlimitAddressSpace;
#[cfg(target_os = "linux")]
use blut::containment::systemd::SystemdCgroup;
use blut::containment::{CapSpec, Containment, WrappedRun};

/// Writes an executable `bin/p` under `root` that prints `word`.
fn write_p(root: &Path, word: &str) {
    let bin = root.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let p = bin.join("p");
    std::fs::write(&p, format!("#!/bin/sh\necho {word}\n")).unwrap();
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
}

#[cfg(target_os = "linux")]
fn argv(run: &WrappedRun) -> Vec<String> {
    run.command
        .as_std()
        .get_args()
        .map(|a| a.to_string_lossy().into_owned())
        .collect()
}

/// The command after `systemd-run`'s `--` terminator.
#[cfg(target_os = "linux")]
fn kernel_command(run: &WrappedRun) -> Vec<String> {
    let argv = argv(run);
    let dd = argv.iter().position(|a| a == "--").expect("-- terminator");
    argv[dd + 1..].to_vec()
}

fn small_caps() -> CapSpec {
    CapSpec::new().with_mem_max(Some(256 * 1024 * 1024))
}

#[cfg(target_os = "linux")]
#[test]
fn the_systemd_argv_holds_the_absolute_program_and_a_bare_name_untouched() {
    let caps = small_caps();
    let job = Path::new("/srv/blut/job");
    let relative = SystemdCgroup
        .wrap_command(
            Path::new("bin/p"),
            &["x".into()],
            job,
            &[],
            "blut-relative-program",
            &caps,
        )
        .expect("wrap bin/p");
    assert_eq!(
        kernel_command(&relative),
        ["/srv/blut/job/bin/p".to_string(), "x".to_string()]
    );
    assert!(argv(&relative).contains(&"--working-directory=/srv/blut/job".to_string()));

    let bare_name = SystemdCgroup
        .wrap_command(
            Path::new("python3"),
            &["train.py".into()],
            job,
            &[],
            "blut-relative-program",
            &caps,
        )
        .expect("wrap python3");
    assert_eq!(
        kernel_command(&bare_name),
        ["python3".to_string(), "train.py".to_string()]
    );
}

/// The backends that start the program themselves get the name as given.
#[test]
fn the_self_starting_backends_pass_the_program_unchanged() {
    let caps = small_caps();
    let job = Path::new("/srv/blut/job");
    let backends: [&dyn Containment; 2] = [&Bare, &RlimitAddressSpace];
    for backend in backends {
        for program in ["bin/p", "python3"] {
            let run = backend
                .wrap_command(
                    Path::new(program),
                    &[],
                    job,
                    &[],
                    "blut-relative-program",
                    &caps,
                )
                .expect("wrap");
            assert_eq!(
                run.command.as_std().get_program(),
                program,
                "{}",
                backend.kind()
            );
        }
    }
}

/// Runs `run` to completion and returns its trimmed stdout.
async fn stdout_of(mut run: WrappedRun, what: &str) -> String {
    let out = tokio::time::timeout(Duration::from_secs(60), run.command.output())
        .await
        .unwrap_or_else(|_| panic!("{what}: timed out"))
        .unwrap_or_else(|e| panic!("{what}: spawn: {e}"));
    assert!(
        out.status.success(),
        "{what}: {:?}, stderr: {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

/// Two different `bin/p` files: one under the node's `cwd`, one in the
/// caller's folder. Every backend runs the one under `cwd`.
#[tokio::test]
async fn two_bin_p_files_the_one_under_cwd_runs() {
    let tmp = tempfile::tempdir().unwrap();
    let cwd = tmp.path().join("node");
    let caller = tmp.path().join("caller");
    write_p(&cwd, "from-cwd");
    write_p(&caller, "from-caller");
    let caps = small_caps();
    let program = Path::new("bin/p");

    // The bare and rlimit children are started by this process, so its own
    // folder is the caller's. No other test in this binary reads it.
    let before: PathBuf = std::env::current_dir().unwrap();
    std::env::set_current_dir(&caller).unwrap();
    let mut seen = Vec::new();
    let backends: [&dyn Containment; 2] = [&Bare, &RlimitAddressSpace];
    for backend in backends {
        let run = backend
            .wrap_command(program, &[], &cwd, &[], "blut-relative-program", &caps)
            .expect("wrap");
        seen.push((backend.kind(), stdout_of(run, backend.kind()).await));
    }
    std::env::set_current_dir(before).unwrap();

    #[cfg(target_os = "linux")]
    if SystemdCgroup.available() == Availability::Present {
        let unit = format!("blut-relative-program-{}", std::process::id());
        let mut run = SystemdCgroup
            .wrap_command(program, &[], &cwd, &[], &unit, &caps)
            .expect("wrap");
        // `systemd-run` itself starts in the caller's folder.
        run.command.current_dir(&caller);
        seen.push(("systemd", stdout_of(run, "systemd").await));
    } else {
        eprintln!("skipped systemd: no user systemd manager on this host");
    }

    for (kind, out) in &seen {
        assert_eq!(out, "from-cwd", "{kind} ran the wrong bin/p");
    }
}
