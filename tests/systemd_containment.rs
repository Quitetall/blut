// The systemd backend through `LocalSystemd::spawn_contained`, on a host with
// a systemd user manager (systemd 250 or later). Skipped, loudly, elsewhere:
// CI runners usually have no user bus, and this is what the fallback tests in
// `contained_child.rs` cover. One test function so the environment it sets is
// never seen by a concurrent test.
//
// What it pins, each observed from outside:
//   - the stage runs in a transient `systemd-run --user` service with the
//     launcher's MemoryMax, and the exit status passes through;
//   - it sees the caller's environment, and an explicit value wins;
//   - the systemd peak is read from stderr when it is pumped, and every line
//     still reaches the sink;
//   - an OOM kill at the cap is reported, and a plain failed exit is not;
//   - cancelling kills the whole tree, the grandchild included, and stops the
//     unit, although the direct child is only the systemd-run client;
//   - dropping the value stops the unit too;
//   - a tree that ignores SIGTERM is SIGKILLed 10 s into a cancel
//     (`TimeoutStopSec=10s` in the unit), not after the manager's default;
//   - no unit is left behind;
//   - with BLUT_REQUIRE_SYSTEMD_LIVE set (it creates `blut-test.slice` in the
//     user manager, so only on request), a plan node's slice and CPU and IO
//     needs land on its unit: `Slice=`, `CPUQuota=` and `IOWeight=` (#138).
// With BLUT_REQUIRE_SYSTEMD_LIVE set, a host without a usable user manager is
// a failure instead of a skip.
#![cfg(target_os = "linux")]

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use blut::config::launcher::{LocalSystemd, SpawnRequest};
use blut::jobs::NodeScope;
use blut_types::admission::QueueClass;
use tokio_util::sync::CancellationToken;

fn user_bus_with_setenv_by_name() -> bool {
    let bus = std::process::Command::new("systemctl")
        .args(["--user", "show-environment"])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    let version = std::process::Command::new("systemd-run")
        .arg("--version")
        .output()
        .ok()
        .and_then(|o| {
            String::from_utf8_lossy(&o.stdout)
                .split_whitespace()
                .nth(1)
                .and_then(|v| v.parse::<u32>().ok())
        });
    bus && version.is_some_and(|v| v >= 250)
}

fn unit_state(unit: &str) -> String {
    std::process::Command::new("systemctl")
        .args(["--user", "is-active", &format!("{unit}.service")])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

async fn wait_unit_gone(unit: &str) {
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    loop {
        let state = unit_state(unit);
        if !matches!(state.as_str(), "active" | "activating" | "deactivating") {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "{unit} still {state} 30 s after teardown"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

fn alive(pid: i32) -> bool {
    if nix::sys::signal::kill(nix::unistd::Pid::from_raw(pid), None).is_err() {
        return false;
    }
    std::fs::read_to_string(format!("/proc/{pid}/stat"))
        .ok()
        .and_then(|s| {
            s.rsplit_once(')')
                .map(|(_, r)| r.trim_start().starts_with('Z'))
        })
        .is_none_or(|zombie| !zombie)
}

async fn read_pids(path: &Path) -> Vec<i32> {
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    loop {
        if let Ok(s) = std::fs::read_to_string(path) {
            let pids: Vec<i32> = s
                .split_whitespace()
                .filter_map(|p| p.parse().ok())
                .collect();
            if pids.len() == 2 {
                return pids;
            }
        }
        assert!(std::time::Instant::now() < deadline, "no pids in {path:?}");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// `sh` that records its own pid and a sleeping grandchild's, then waits.
fn tree_script(pidfile: &Path) -> Vec<String> {
    let script = format!(
        "sleep 600 & echo $$ $! > {}.tmp && mv {0}.tmp {0}; wait",
        pidfile.display()
    );
    vec!["sh".into(), "-c".into(), script]
}

/// [`tree_script`], but both processes ignore SIGTERM (an ignored signal
/// stays ignored across `exec`), as a trainer that traps it and hangs does.
fn stubborn_tree_script(pidfile: &Path) -> Vec<String> {
    let script = format!(
        "trap '' TERM; sleep 600 & echo $$ $! > {}.tmp && mv {0}.tmp {0}; wait",
        pidfile.display()
    );
    vec!["sh".into(), "-c".into(), script]
}

/// The names of the user manager's environment that a stage can go
/// without: not the ones `systemd-run` needs to reach the manager, nor
/// `PATH`, `HOME`, the locale or the temporary directory.
fn spare_manager_variables() -> Vec<String> {
    let out = std::process::Command::new("systemctl")
        .args(["--user", "show-environment"])
        .output()
        .expect("systemctl --user show-environment");
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|line| line.split_once('=').map(|(name, _)| name.to_string()))
        .filter(|name| {
            !name.is_empty()
                && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                && !name.starts_with("LC_")
                && !name.starts_with("XDG_")
                && ![
                    "PATH",
                    "HOME",
                    "USER",
                    "LOGNAME",
                    "LANG",
                    "TMPDIR",
                    "DBUS_SESSION_BUS_ADDRESS",
                ]
                .contains(&name.as_str())
        })
        .collect()
}

/// The line `NAME=${NAME-unset}` that a stage prints, `NAME` being `name`:
/// a stage of a clean request when `clean`, else one that inherits this
/// process's environment.
async fn seen_in_a_stage(launcher: &LocalSystemd, dir: &Path, name: &str, clean: bool) -> String {
    let inner = vec![
        "sh".to_string(),
        "-c".to_string(),
        format!("echo \"{name}=${{{name}-unset}}\" >&2"),
    ];
    let mut request = SpawnRequest::new("blut-systemd-test", &inner, dir);
    if clean {
        request = request.with_env_mode(blut::config::launcher::EnvMode::Clean);
    }
    let mut child = launcher
        .spawn_contained_with(request, |c| {
            c.stderr(std::process::Stdio::piped());
        })
        .await
        .expect("spawn_contained_with");
    let unit = child.unit().to_string();
    let lines = Arc::new(Mutex::new(Vec::<String>::new()));
    let sink = Arc::clone(&lines);
    assert!(child.pump_stderr(move |l| sink.lock().unwrap().push(l)));
    let status = tokio::time::timeout(Duration::from_secs(60), child.wait())
        .await
        .expect("exited")
        .expect("wait");
    assert!(status.success(), "{status:?}");
    wait_unit_gone(&unit).await;
    let text = lines.lock().unwrap().join("\n");
    text.lines()
        .find(|l| l.starts_with(&format!("{name}=")))
        .unwrap_or_else(|| panic!("no {name} line: {text}"))
        .to_string()
}

/// Step 1a of the test below.
async fn manager_variables_stay_out(launcher: &LocalSystemd, dir: &Path) {
    let spare = spare_manager_variables();
    let [removed, kept, ..] = spare.as_slice() else {
        eprintln!(
            "skipped 1a: the user manager's environment holds fewer than two \
             variables a stage can go without"
        );
        return;
    };
    let had = std::env::var_os(kept);
    // SAFETY: the only test in this binary.
    unsafe {
        std::env::remove_var(removed);
        std::env::set_var(kept, "from-the-driver");
    }
    assert_eq!(
        seen_in_a_stage(launcher, dir, removed, false).await,
        format!("{removed}=unset"),
        "the manager's value reached the stage"
    );
    assert_eq!(
        seen_in_a_stage(launcher, dir, kept, false).await,
        format!("{kept}=from-the-driver")
    );
    assert_eq!(
        seen_in_a_stage(launcher, dir, kept, true).await,
        format!("{kept}=unset"),
        "a clean request got the manager's value"
    );
    // SAFETY: as above.
    unsafe {
        match had {
            Some(value) => std::env::set_var(kept, value),
            None => std::env::remove_var(kept),
        }
    }
}

#[tokio::test]
async fn the_systemd_backend_contains_reports_and_tears_down() {
    let require_live = std::env::var_os("BLUT_REQUIRE_SYSTEMD_LIVE").is_some_and(|v| !v.is_empty());
    if !user_bus_with_setenv_by_name() {
        assert!(
            !require_live,
            "BLUT_REQUIRE_SYSTEMD_LIVE is set, but there is no systemd user bus here or \
             systemd is older than 250"
        );
        eprintln!(
            "skipped: no systemd user bus here, or systemd older than 250 \
             (BLUT_REQUIRE_SYSTEMD_LIVE=1 makes that a failure)"
        );
        return;
    }
    // SAFETY: the only test in this binary.
    unsafe {
        std::env::remove_var("BLUT_NO_CONTAIN");
        std::env::set_var("BLUT_CONTAINMENT", "systemd");
        std::env::set_var("BLUT_TEST_INHERITED", "from-the-driver");
        std::env::set_var("BLUT_TEST_OVERRIDDEN", "inherited");
    }
    let tmp = tempfile::tempdir().unwrap();
    let launcher = LocalSystemd {
        mem_max: "256M".into(),
        ..LocalSystemd::default()
    };

    // 1. Placement, cap, environment, exit status, peak through the pump.
    let inner = vec![
        "sh".to_string(),
        "-c".to_string(),
        "echo \"inherited=$BLUT_TEST_INHERITED overridden=$BLUT_TEST_OVERRIDDEN\" >&2; \
         printf 'verbatim=%s\\n' \"$1\" >&2; cat /proc/self/cgroup >&2; exit 3"
            .to_string(),
        "sh".to_string(),
        // systemd expands `$` in a service's command line unless told not to.
        "a$b$$c${HOME}".to_string(),
    ];
    let mut child = launcher
        .spawn_contained(
            "blut-systemd-test",
            &inner,
            tmp.path(),
            &[("BLUT_TEST_OVERRIDDEN".into(), "explicit".into())],
            |c| {
                c.stderr(std::process::Stdio::piped());
            },
        )
        .await
        .expect("spawn_contained");
    assert_eq!(child.kind(), "systemd");
    let unit = child.unit().to_string();
    let lines = Arc::new(Mutex::new(Vec::<String>::new()));
    let sink = Arc::clone(&lines);
    assert!(child.pump_stderr(move |l| sink.lock().unwrap().push(l)));
    let status = tokio::time::timeout(Duration::from_secs(60), child.wait())
        .await
        .expect("exited")
        .expect("wait");
    assert_eq!(status.code(), Some(3), "the service's exit status");
    let text = lines.lock().unwrap().join("\n");
    assert!(
        text.contains("inherited=from-the-driver overridden=explicit"),
        "environment: {text}"
    );
    assert!(
        text.contains("verbatim=a$b$$c${HOME}"),
        "an argument was rewritten on its way through systemd-run: {text}"
    );
    assert!(
        text.contains(&format!("{unit}.service")),
        "not in its own unit's cgroup: {text}"
    );
    let peak = child.peak_bytes().expect("Memory peak scraped from stderr");
    assert!(peak > 0, "peak {peak}");
    assert_eq!(
        child.oom_kills(),
        Some(0),
        "a failed exit the kernel did not OOM-kill is not an OOM"
    );
    wait_unit_gone(&unit).await;

    // 1a. A unit starts from the user manager's environment, and `--setenv`
    // only adds to it: a variable of the manager's that this process does
    // not have (one blut-web removed, say) does not reach the stage, nor,
    // in a clean request, one it has but does not pass.
    manager_variables_stay_out(&launcher, tmp.path()).await;

    // 1b. A tree the kernel OOM-kills at the cap says so. Almost no swap
    // (zero is not expressible: it means "default"), or it would page out
    // instead of dying.
    let tight = LocalSystemd {
        mem_max: "64M".into(),
        mem_high: "64M".into(),
        swap_max: "1M".into(),
    };
    let mut child = tight
        .spawn_contained(
            "blut-systemd-test",
            &[
                "sh".to_string(),
                "-c".to_string(),
                "head -c 700000000 /dev/zero | tail".to_string(),
            ],
            tmp.path(),
            &[],
            |c| {
                c.stderr(std::process::Stdio::piped());
            },
        )
        .await
        .expect("spawn hog");
    let unit = child.unit().to_string();
    assert!(child.pump_stderr(|_| {}));
    let status = tokio::time::timeout(Duration::from_secs(120), child.wait())
        .await
        .expect("hog exited")
        .expect("wait");
    assert!(!status.success(), "the hog fit in 64M: {status:?}");
    assert_eq!(child.oom_kills(), Some(1), "unit result was not oom-kill");
    wait_unit_gone(&unit).await;

    // The cap reached the unit: while one runs, its MemoryMax is the
    // launcher's 256 MiB.
    let pidfile = tmp.path().join("tree.pids");
    let mut child = launcher
        .spawn_contained(
            "blut-systemd-test",
            &tree_script(&pidfile),
            tmp.path(),
            &[],
            |_| {},
        )
        .await
        .expect("spawn tree");
    let unit = child.unit().to_string();
    let pids = read_pids(&pidfile).await;
    let max = std::process::Command::new("systemctl")
        .args([
            "--user",
            "show",
            "-p",
            "MemoryMax",
            "--value",
            &format!("{unit}.service"),
        ])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap();
    assert_eq!(
        max,
        (256u64 * 1024 * 1024).to_string(),
        "MemoryMax of {unit}"
    );

    // 2. Cancel kills the whole tree and stops the unit.
    for &pid in &pids {
        assert!(alive(pid), "pid {pid} was not running before the cancel");
    }
    let cancel = CancellationToken::new();
    cancel.cancel();
    let outcome = tokio::time::timeout(Duration::from_secs(60), child.wait_or_cancel(&cancel))
        .await
        .expect("cancelled within 60 s")
        .expect("wait_or_cancel");
    assert!(outcome.is_none());
    for &pid in &pids {
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        while alive(pid) {
            assert!(
                std::time::Instant::now() < deadline,
                "pid {pid} survived the cancel"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
    wait_unit_gone(&unit).await;

    // 3. Killing only the direct child (the systemd-run client) must not
    // orphan the service: the teardown after it exits stops the unit.
    std::fs::remove_file(&pidfile).unwrap();
    let mut child = launcher
        .spawn_contained(
            "blut-systemd-test",
            &tree_script(&pidfile),
            tmp.path(),
            &[],
            |_| {},
        )
        .await
        .expect("spawn tree");
    let unit = child.unit().to_string();
    let pids = read_pids(&pidfile).await;
    let client = child.id().expect("client pid");
    nix::sys::signal::kill(
        nix::unistd::Pid::from_raw(client as i32),
        nix::sys::signal::Signal::SIGKILL,
    )
    .unwrap();
    let _ = tokio::time::timeout(Duration::from_secs(60), child.wait())
        .await
        .expect("client reaped");
    for &pid in &pids {
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        while alive(pid) {
            assert!(
                std::time::Instant::now() < deadline,
                "pid {pid} outlived its killed client"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
    wait_unit_gone(&unit).await;

    // 4. Dropping the value before the child exits stops the unit too.
    std::fs::remove_file(&pidfile).unwrap();
    let child = launcher
        .spawn_contained(
            "blut-systemd-test",
            &tree_script(&pidfile),
            tmp.path(),
            &[],
            |c| {
                c.kill_on_drop(true);
            },
        )
        .await
        .expect("spawn tree");
    let unit = child.unit().to_string();
    let pids = read_pids(&pidfile).await;
    drop(child);
    for &pid in &pids {
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        while alive(pid) {
            assert!(
                std::time::Instant::now() < deadline,
                "pid {pid} survived the drop"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
    wait_unit_gone(&unit).await;

    // 5. A tree that ignores SIGTERM is SIGKILLed 10 s into the cancel, as
    // under rlimit/bare, not after the user manager's DefaultTimeoutStopSec
    // (90 s unless configured). The unit itself must say so: the manager on
    // the host running this may already default to 10 s.
    std::fs::remove_file(&pidfile).unwrap();
    let mut child = launcher
        .spawn_contained(
            "blut-systemd-test",
            &stubborn_tree_script(&pidfile),
            tmp.path(),
            &[],
            |_| {},
        )
        .await
        .expect("spawn stubborn tree");
    let unit = child.unit().to_string();
    let pids = read_pids(&pidfile).await;
    let unit_file = std::process::Command::new("systemctl")
        .args(["--user", "cat", &format!("{unit}.service")])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap();
    assert!(
        unit_file.lines().any(|l| l.trim() == "TimeoutStopSec=10s"),
        "{unit} does not set its stop timeout:\n{unit_file}"
    );
    let started = std::time::Instant::now();
    let cancel = CancellationToken::new();
    cancel.cancel();
    let outcome = tokio::time::timeout(Duration::from_secs(60), child.wait_or_cancel(&cancel))
        .await
        .expect("cancelled within 60 s")
        .expect("wait_or_cancel");
    assert!(outcome.is_none());
    for &pid in &pids {
        while alive(pid) {
            assert!(
                started.elapsed() < Duration::from_secs(25),
                "pid {pid} ignored SIGTERM and was still alive {:?} into the cancel",
                started.elapsed()
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
    // It took the SIGKILL: SIGTERM alone did not end the tree.
    assert!(
        started.elapsed() >= Duration::from_secs(9),
        "the tree ended {:?} into the cancel, before the stop timeout",
        started.elapsed()
    );
    wait_unit_gone(&unit).await;

    // 6. A plan node's slice and needs reach its unit (#138): the unit runs in
    // the node's slice, its `cpu=1` is a 100 % quota (one second of CPU per
    // second) and its `io=200` the IO weight. systemd creates
    // `blut-test.slice` (and its parent `blut.slice`) in the user manager for
    // it, so this runs only on request; the test slice is stopped at the end,
    // the parent left alone (an operator may use it).
    if !require_live {
        eprintln!("skipped the node slice part: set BLUT_REQUIRE_SYSTEMD_LIVE=1 to run it");
        return;
    }
    let job = tmp.path().join("20261209-000000-000000001");
    std::fs::create_dir_all(&job).unwrap();
    // `cpu=` maps to `CPUQuota=` only in a class that turns
    // `cpu_quota_from_needs` on (off by default).
    let scope = NodeScope::new(0, QueueClass::Ci)
        .with_slice(Some("blut-test.slice".into()))
        .with_needs(Some("cpu=1,io=200".parse().unwrap()))
        .with_class_settings(Some(
            blut::config::broker::classes::ClassSettings::new().with_cpu_quota_from_needs(true),
        ));
    // Long enough to read the properties while the unit is loaded:
    // `--collect` unloads it once it exits.
    let inner = ["sleep".to_string(), "5".to_string()];
    let spawn = launcher.spawn_contained_with(
        SpawnRequest::new("blut-systemd-test", &inner, tmp.path()),
        |_| {},
    );
    let mut child = blut::jobs::in_node(job.clone(), scope, spawn)
        .await
        .expect("spawn a slice-bearing node under systemd");
    let unit = child.unit().to_string();
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while unit_state(&unit) != "active" {
        assert!(
            std::time::Instant::now() < deadline,
            "{unit} not active 30 s after the spawn"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let shown = std::process::Command::new("systemctl")
        .args([
            "--user",
            "show",
            "-p",
            "Slice",
            "-p",
            "CPUQuotaPerSecUSec",
            "-p",
            "IOWeight",
            "-p",
            "ControlGroup",
            &format!("{unit}.service"),
        ])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap();
    let property = |name: &str| {
        shown
            .lines()
            .find_map(|l| l.strip_prefix(&format!("{name}=")))
            .unwrap_or_else(|| panic!("no {name} for {unit}:\n{shown}"))
            .to_string()
    };
    assert_eq!(property("Slice"), "blut-test.slice", "{shown}");
    assert_eq!(property("CPUQuotaPerSecUSec"), "1s", "{shown}");
    assert_eq!(property("IOWeight"), "200", "{shown}");
    assert!(
        property("ControlGroup").ends_with(&format!("/blut.slice/blut-test.slice/{unit}.service")),
        "{unit} is not in the slice's cgroup:\n{shown}"
    );
    let status = tokio::time::timeout(Duration::from_secs(60), child.wait())
        .await
        .expect("sleep exited")
        .expect("wait");
    assert!(status.success(), "{status:?}");
    // The unit is the node's, recorded with the job.
    let by_node = std::fs::read_to_string(job.join("systemd_units_by_node")).unwrap();
    assert!(
        by_node.lines().any(|l| l == format!("0 {unit}")),
        "{unit} not recorded for node 0:\n{by_node}"
    );
    wait_unit_gone(&unit).await;
    let _ = std::process::Command::new("systemctl")
        .args(["--user", "stop", "blut-test.slice"])
        .status();
}
