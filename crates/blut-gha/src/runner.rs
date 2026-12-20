// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut-gha runner`: the ticket's one node, run by blut once the ledger
//! admits it. It holds no credential of its own:
//!
//! 1. it takes one of the repository's slot directories with an exclusive
//!    lock (`<work_root>/.slot-<N>.lock`); slot N's agent is
//!    `<work_root>/<N>/run.sh` and it registers as `<prefix>-<N>`, so the
//!    hpr-ci-work/N layout and HPR's `hpr-local-N` runner names stay;
//! 2. it writes `$XDG_RUNTIME_DIR/blut-gha/<ticket>/admitted.json`;
//! 3. it starts `blut-gha-poll.service` (`systemctl --user start
//!    --no-block`), again every 15 s while it waits;
//! 4. the poll oneshot mints the jitconfig and writes it beside the marker
//!    with mode 0600; the runner refuses a file any wider, reads it, DELETES
//!    it, and only then starts `run.sh`, with the config in
//!    `ACTIONS_RUNNER_INPUT_JITCONFIG` or as `--jitconfig`;
//! 5. no config within 90 s: exit 75, and blut releases the lease;
//! 6. `run.sh` lives at most `--max-job-secs`: then SIGTERM, and SIGKILL
//!    60 s later (host-runner.sh's MAX_JOB_SECS), exit 124.
//!
//! The registration is deleted by the poller's reaper once it is offline:
//! the runner has no token to do it with.
//!
//! Exit codes: run.sh's own; 75 no slot or no config in time; 78 a refused
//! config file or a missing agent; 124 killed at the lifetime bound.

use std::fs::File;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::Child;
use std::time::{Duration, Instant};

use crate::auth::Secret;
use crate::config::JitconfigVia;
use crate::ticket::{
    ADMITTED_FILE, Admitted, JITCONFIG_FILE, POLL_UNIT, RUNTIME_SUBDIR, WORK_FOLDER, safe_id,
};
use crate::{EXIT_CONFIG, EXIT_TEMPFAIL, Env, Log, state};

/// The exit code of a runner killed at its lifetime bound (as `timeout`).
pub const EXIT_TIMEOUT: u8 = 124;

/// The runner's arguments.
#[derive(Debug, Clone)]
pub struct RunnerArgs {
    /// `owner/repo`.
    pub repo: String,
    /// The ticket id.
    pub ticket: String,
    /// The slot directories' parent.
    pub work_root: PathBuf,
    /// How many slots.
    pub slots: u32,
    /// Runners are `<prefix>-<slot>`.
    pub runner_prefix: String,
    /// How run.sh gets the config.
    pub jitconfig_via: JitconfigVia,
    /// run.sh's longest life.
    pub max_job_secs: u64,
}

/// The runner's clocks; tests shorten them.
#[derive(Debug, Clone, Copy)]
pub struct Timing {
    /// How long to wait for the jitconfig.
    pub config_wait: Duration,
    /// How often to look for it.
    pub poll: Duration,
    /// How often to start the poll unit again while waiting.
    pub retrigger: Duration,
    /// SIGTERM to SIGKILL at the lifetime bound.
    pub kill_grace: Duration,
}

impl Default for Timing {
    fn default() -> Self {
        Self {
            config_wait: Duration::from_secs(90),
            poll: Duration::from_millis(250),
            retrigger: Duration::from_secs(15),
            kill_grace: Duration::from_secs(60),
        }
    }
}

/// A held slot: its lock lives as long as this.
struct Slot {
    n: u32,
    agent: PathBuf,
    _lock: File,
}

fn take_slot(work_root: &Path, slots: u32) -> std::io::Result<Option<Slot>> {
    state::create_private_dir(work_root)?;
    for n in 1..=slots {
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create(true).truncate(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.mode(0o600);
        }
        let f = opts.open(work_root.join(format!(".slot-{n}.lock")))?;
        match f.try_lock() {
            Ok(()) => {
                return Ok(Some(Slot {
                    n,
                    agent: work_root.join(n.to_string()),
                    _lock: f,
                }));
            }
            Err(std::fs::TryLockError::WouldBlock) => continue,
            Err(std::fs::TryLockError::Error(e)) => return Err(e),
        }
    }
    Ok(None)
}

/// Read the jitconfig at `path` if it is a regular file of mode 0600 owned
/// like `dir`, then delete it. A wider file is deleted and refused.
fn take_config(path: &Path, dir: &Path) -> Result<Secret, String> {
    let meta = std::fs::symlink_metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let refuse = |why: String| {
        let _ = std::fs::remove_file(path);
        Err(format!("refusing {}: {why}", path.display()))
    };
    if !meta.file_type().is_file() {
        return refuse("not a regular file".into());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        let mode = meta.mode() & 0o7777;
        if mode != 0o600 {
            return refuse(format!("mode {mode:o}, not 600"));
        }
        let owner = std::fs::metadata(dir).map(|m| m.uid()).ok();
        if owner != Some(meta.uid()) {
            return refuse("not owned by this user".into());
        }
    }
    #[cfg(not(unix))]
    let _ = dir;
    let mut text = String::new();
    let read = File::open(path).and_then(|mut f| f.read_to_string(&mut text));
    // Deleted before run.sh starts, whatever happens next.
    let removed = std::fs::remove_file(path);
    let secret = Secret::new(text.trim().to_string());
    drop(text);
    read.map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    removed.map_err(|e| format!("cannot delete {}: {e}", path.display()))?;
    if secret.expose().is_empty() {
        return Err(format!("{} was empty", path.display()));
    }
    Ok(secret)
}

fn trigger_poll(env: Env<'_>, log: &mut Log<'_>) {
    let systemctl = env("BLUT_SYSTEMCTL")
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "systemctl".into());
    let st = crate::child_command(&systemctl, env)
        .args(["--user", "start", "--no-block", POLL_UNIT])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .status();
    match st {
        Ok(s) if s.success() => {}
        Ok(s) => log.line(format!(
            "systemctl --user start {POLL_UNIT} exited {}",
            s.code().unwrap_or(-1)
        )),
        Err(e) => log.line(format!("cannot start systemctl: {e}")),
    }
}

/// `blut-gha runner`.
pub fn run(args: &RunnerArgs, env: Env<'_>, timing: Timing, now: u64, log: &mut Log<'_>) -> u8 {
    if !safe_id(&args.ticket) {
        log.line(format!("--ticket {:?} is not a ticket id", args.ticket));
        return EXIT_CONFIG;
    }
    if args.slots == 0 || !args.work_root.is_absolute() {
        log.line("--slots must be at least 1 and --work-root absolute");
        return EXIT_CONFIG;
    }
    let Some(runtime) = env("XDG_RUNTIME_DIR").filter(|v| !v.is_empty()) else {
        log.line("XDG_RUNTIME_DIR is not set: the ticket must pass it (env_pass)");
        return EXIT_CONFIG;
    };
    let slot = match take_slot(&args.work_root, args.slots) {
        Ok(Some(s)) => s,
        Ok(None) => {
            log.line(format!(
                "{}: all {} slots under {} are held; releasing the lease",
                args.repo,
                args.slots,
                args.work_root.display()
            ));
            return EXIT_TEMPFAIL;
        }
        Err(e) => {
            log.line(format!(
                "cannot lock a slot under {}: {e}",
                args.work_root.display()
            ));
            return EXIT_TEMPFAIL;
        }
    };
    let run_sh = slot.agent.join("run.sh");
    if !run_sh.is_file() {
        log.line(format!(
            "{} is missing: install the actions runner in slot {}",
            run_sh.display(),
            slot.n
        ));
        return EXIT_CONFIG;
    }
    let runner_name = format!("{}-{}", args.runner_prefix, slot.n);
    let dir = PathBuf::from(runtime)
        .join(RUNTIME_SUBDIR)
        .join(&args.ticket);
    let config_path = dir.join(JITCONFIG_FILE);
    let marker = Admitted {
        repo: args.repo.clone(),
        ticket: args.ticket.clone(),
        runner_name: runner_name.clone(),
        slot: slot.n,
        admitted_at: now,
    };
    let written = state::create_private_dir(&dir).and_then(|()| {
        let _ = std::fs::remove_file(&config_path);
        let body = serde_json::to_vec_pretty(&marker).map_err(std::io::Error::other)?;
        state::write_private(&dir.join(ADMITTED_FILE), &body)
    });
    if let Err(e) = written {
        log.line(format!(
            "cannot write the admission marker in {}: {e}",
            dir.display()
        ));
        return EXIT_TEMPFAIL;
    }
    log.line(format!(
        "{}: ticket {} admitted in slot {} as {runner_name}; asking the poller for a jitconfig",
        args.repo, args.ticket, slot.n
    ));

    // Wait for the config.
    let start = Instant::now();
    let mut last_trigger: Option<Instant> = None;
    let config = loop {
        if config_path.exists() {
            match take_config(&config_path, &dir) {
                Ok(c) => break c,
                Err(e) => {
                    log.line(e);
                    return EXIT_CONFIG;
                }
            }
        }
        if start.elapsed() >= timing.config_wait {
            log.line(format!(
                "{}: no jitconfig within {} s; releasing the lease (exit 75)",
                args.repo,
                timing.config_wait.as_secs()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            return EXIT_TEMPFAIL;
        }
        if last_trigger.is_none_or(|t| t.elapsed() >= timing.retrigger) {
            trigger_poll(env, log);
            last_trigger = Some(Instant::now());
        }
        std::thread::sleep(timing.poll);
    };

    // run.sh, in its agent, with the node's own environment.
    let mut cmd = std::process::Command::new(&run_sh);
    cmd.current_dir(&slot.agent)
        .stdin(std::process::Stdio::null());
    match args.jitconfig_via {
        JitconfigVia::Arg => {
            cmd.arg("--jitconfig").arg(config.expose());
        }
        _ => {
            cmd.env("ACTIONS_RUNNER_INPUT_JITCONFIG", config.expose());
        }
    }
    let child = cmd.spawn();
    drop(cmd);
    drop(config);
    let child = match child {
        Ok(c) => c,
        Err(e) => {
            log.line(format!("cannot start {}: {e}", run_sh.display()));
            return EXIT_TEMPFAIL;
        }
    };
    log.line(format!(
        "{}: {runner_name} started (work folder {WORK_FOLDER}, at most {} s)",
        args.repo, args.max_job_secs
    ));
    wait_bounded(
        child,
        Duration::from_secs(args.max_job_secs),
        timing,
        env,
        log,
    )
}

fn exit_of(st: std::process::ExitStatus) -> u8 {
    if let Some(c) = st.code() {
        return u8::try_from(c).unwrap_or(1);
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt as _;
        if let Some(sig) = st.signal() {
            return u8::try_from(128 + sig).unwrap_or(1);
        }
    }
    1
}

fn wait_bounded(
    mut child: Child,
    limit: Duration,
    timing: Timing,
    env: Env<'_>,
    log: &mut Log<'_>,
) -> u8 {
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(st)) => {
                let code = exit_of(st);
                if code != 0 {
                    log.line(format!(
                        "run.sh exited {code} (a failing job is a normal outcome)"
                    ));
                }
                return code;
            }
            Ok(None) => {}
            Err(e) => {
                log.line(format!("cannot wait for run.sh: {e}"));
                let _ = child.kill();
                return EXIT_TEMPFAIL;
            }
        }
        if start.elapsed() >= limit {
            break;
        }
        std::thread::sleep(
            Duration::from_millis(500).min(timing.poll.max(Duration::from_millis(50))),
        );
    }
    log.line(format!(
        "KILLING run.sh after {} s (max_job_secs): SIGTERM, SIGKILL in {} s",
        limit.as_secs(),
        timing.kill_grace.as_secs()
    ));
    let _ = crate::child_command(std::ffi::OsStr::new("kill"), env)
        .args(["-TERM", &child.id().to_string()])
        .status();
    let grace = Instant::now();
    while grace.elapsed() < timing.kill_grace {
        if let Ok(Some(_)) = child.try_wait() {
            return EXIT_TIMEOUT;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    let _ = child.kill();
    let _ = child.wait();
    EXIT_TIMEOUT
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::ffi::OsString;
    use std::os::unix::fs::PermissionsExt as _;

    struct World {
        _tmp: tempfile::TempDir,
        root: PathBuf,
    }

    impl World {
        fn new() -> Self {
            let tmp = tempfile::tempdir().unwrap();
            let root = tmp.path().to_path_buf();
            std::fs::create_dir_all(root.join("runtime")).unwrap();
            std::fs::create_dir_all(root.join("bin")).unwrap();
            // systemctl records its calls.
            let sc = root.join("bin/systemctl");
            std::fs::write(
                &sc,
                format!(
                    "#!/bin/sh\necho \"$*\" >> '{}'\n",
                    root.join("systemctl.log").display()
                ),
            )
            .unwrap();
            std::fs::set_permissions(&sc, std::fs::Permissions::from_mode(0o755)).unwrap();
            for n in 1..=2 {
                let agent = root.join("work").join(n.to_string());
                std::fs::create_dir_all(&agent).unwrap();
                // run.sh reports how it got the config and whether the config
                // file still exists; `sleep` and `exit` files in its agent
                // set how long it runs and how it exits.
                let run = agent.join("run.sh");
                std::fs::write(
                    &run,
                    format!(
                        "#!/bin/sh\n{{ echo \"cwd=$(pwd)\"; echo \"args=$*\"; \
                         echo \"env=${{ACTIONS_RUNNER_INPUT_JITCONFIG:-}}\"; \
                         ls '{rt}'/*/ 2>/dev/null; }} > '{log}'\n\
                         [ -f '{a}/sleep' ] && exec sleep \"$(cat '{a}/sleep')\"\n\
                         [ -f '{a}/exit' ] && exit \"$(cat '{a}/exit')\"\nexit 0\n",
                        rt = root.join("runtime/blut-gha").display(),
                        log = root.join(format!("run-{n}.log")).display(),
                        a = agent.display(),
                    ),
                )
                .unwrap();
                std::fs::set_permissions(&run, std::fs::Permissions::from_mode(0o755)).unwrap();
            }
            Self { _tmp: tmp, root }
        }

        fn env(&self) -> BTreeMap<&'static str, OsString> {
            BTreeMap::from([
                (
                    "XDG_RUNTIME_DIR",
                    self.root.join("runtime").into_os_string(),
                ),
                (
                    "PATH",
                    OsString::from(format!("{}:/usr/bin:/bin", self.root.join("bin").display())),
                ),
            ])
        }

        fn args(&self, ticket: &str) -> RunnerArgs {
            RunnerArgs {
                repo: "o/alpha".into(),
                ticket: ticket.into(),
                work_root: self.root.join("work"),
                slots: 2,
                runner_prefix: "alpha-local".into(),
                jitconfig_via: JitconfigVia::Env,
                max_job_secs: 60,
            }
        }

        fn marker_dir(&self, ticket: &str) -> PathBuf {
            self.root.join("runtime/blut-gha").join(ticket)
        }
    }

    fn fast() -> Timing {
        Timing {
            config_wait: Duration::from_millis(1500),
            poll: Duration::from_millis(20),
            retrigger: Duration::from_millis(500),
            kill_grace: Duration::from_millis(300),
        }
    }

    fn run_with(w: &World, args: &RunnerArgs, timing: Timing) -> (u8, String) {
        let env = w.env();
        let get = |k: &str| env.get(k).cloned();
        let mut buf = Vec::new();
        let code = run(
            args,
            &get,
            timing,
            1_800_000_000,
            &mut Log { out: &mut buf },
        );
        (code, String::from_utf8(buf).unwrap())
    }

    /// Plays the poller: once the marker appears and the runner has started
    /// the poll unit, write `config` with `mode`. A real poller runs only when
    /// started; answering before the trigger let a fast poller race the
    /// runner's first trigger, leaving no systemctl call to assert on.
    fn poller(
        w: &World,
        ticket: &str,
        config: &'static str,
        mode: u32,
    ) -> std::thread::JoinHandle<()> {
        let dir = w.marker_dir(ticket);
        let triggered = w.root.join("systemctl.log");
        std::thread::spawn(move || {
            for _ in 0..200 {
                if dir.join(ADMITTED_FILE).exists() && triggered.exists() {
                    let p = dir.join(JITCONFIG_FILE);
                    let tmp = dir.join(".jit.tmp");
                    std::fs::write(&tmp, config).unwrap();
                    std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(mode)).unwrap();
                    std::fs::rename(&tmp, &p).unwrap();
                    return;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        })
    }

    #[test]
    fn the_config_is_deleted_before_run_sh_starts_and_the_marker_triggers_the_poll() {
        let w = World::new();
        let t = poller(&w, "blut-gha-alpha-1-1", "JITSECRET1", 0o600);
        let (code, log) = run_with(&w, &w.args("blut-gha-alpha-1-1"), fast());
        t.join().unwrap();
        assert_eq!(code, 0, "{log}");
        let run = std::fs::read_to_string(w.root.join("run-1.log")).unwrap();
        assert!(run.contains("env=JITSECRET1"), "{run}");
        assert!(
            run.contains(&format!("cwd={}", w.root.join("work/1").display())),
            "{run}"
        );
        assert!(
            !run.contains(JITCONFIG_FILE),
            "the config file existed when run.sh ran: {run}"
        );
        let marker: Admitted = serde_json::from_slice(
            &std::fs::read(w.marker_dir("blut-gha-alpha-1-1").join(ADMITTED_FILE)).unwrap(),
        )
        .unwrap();
        assert_eq!(marker.runner_name, "alpha-local-1");
        let sc = std::fs::read_to_string(w.root.join("systemctl.log"))
            .unwrap_or_else(|e| panic!("systemctl.log: {e}; runner log: {log}"));
        assert!(
            sc.contains("--user start --no-block blut-gha-poll.service"),
            "{sc}"
        );
        assert!(!log.contains("JITSECRET1"));
    }

    #[test]
    fn the_arg_fallback_passes_jitconfig() {
        let w = World::new();
        let t = poller(&w, "blut-gha-alpha-1-2", "JITSECRET2", 0o600);
        let mut a = w.args("blut-gha-alpha-1-2");
        a.jitconfig_via = JitconfigVia::Arg;
        let (code, log) = run_with(&w, &a, fast());
        t.join().unwrap();
        assert_eq!(code, 0, "{log}");
        let run = std::fs::read_to_string(w.root.join("run-1.log")).unwrap();
        assert!(
            run.contains("args=--jitconfig JITSECRET2") && run.contains("env=\n"),
            "{run}"
        );
    }

    #[test]
    fn concurrent_runners_take_distinct_slots() {
        let w = World::new();
        let a = w.args("blut-gha-alpha-1-3");
        let b = w.args("blut-gha-alpha-1-4");
        let ta = poller(&w, "blut-gha-alpha-1-3", "A", 0o600);
        let tb = poller(&w, "blut-gha-alpha-1-4", "B", 0o600);
        for n in 1..=2 {
            std::fs::write(w.root.join(format!("work/{n}/sleep")), "1").unwrap();
        }
        let world = &w;
        let (ra, rb) = std::thread::scope(|s| {
            let ha = s.spawn(|| run_with(world, &a, fast()));
            let hb = s.spawn(|| run_with(world, &b, fast()));
            (ha.join().unwrap(), hb.join().unwrap())
        });
        ta.join().unwrap();
        tb.join().unwrap();
        assert_eq!((ra.0, rb.0), (0, 0), "{} / {}", ra.1, rb.1);
        let names: std::collections::BTreeSet<String> =
            ["blut-gha-alpha-1-3", "blut-gha-alpha-1-4"]
                .iter()
                .map(|t| {
                    let m: Admitted = serde_json::from_slice(
                        &std::fs::read(w.marker_dir(t).join(ADMITTED_FILE)).unwrap(),
                    )
                    .unwrap();
                    m.runner_name
                })
                .collect();
        assert_eq!(names.len(), 2, "{names:?}");
        // A third, with both slots held, gets none.
        // The runners have returned, so both slots are free; another test's
        // child may hold a copy of a lock fd for a moment (see `eventually`).
        let work = w.root.join("work");
        let l1 = state::eventually("slot", || take_slot(&work, 2).unwrap());
        let l2 = state::eventually("second slot", || take_slot(&work, 2).unwrap());
        assert_ne!(l1.n, l2.n, "both slots are held");
        let (code, log) = run_with(&w, &w.args("blut-gha-alpha-1-5"), fast());
        assert_eq!(code, EXIT_TEMPFAIL, "{log}");
    }

    #[test]
    fn a_wider_config_file_is_refused_and_deleted() {
        let w = World::new();
        let t = poller(&w, "blut-gha-alpha-1-6", "JITSECRET6", 0o644);
        let (code, log) = run_with(&w, &w.args("blut-gha-alpha-1-6"), fast());
        t.join().unwrap();
        assert_eq!(code, EXIT_CONFIG, "{log}");
        assert!(log.contains("mode 644"), "{log}");
        assert!(
            !w.marker_dir("blut-gha-alpha-1-6")
                .join(JITCONFIG_FILE)
                .exists()
        );
        assert!(!w.root.join("run-1.log").exists(), "run.sh started");
    }

    #[test]
    fn no_config_in_time_exits_75_and_clears_the_marker() {
        let w = World::new();
        let (code, log) = run_with(&w, &w.args("blut-gha-alpha-1-7"), fast());
        assert_eq!(code, EXIT_TEMPFAIL, "{log}");
        assert!(log.contains("no jitconfig within"), "{log}");
        assert!(!w.marker_dir("blut-gha-alpha-1-7").exists());
        // It asked the poller more than once while it waited.
        let sc = std::fs::read_to_string(w.root.join("systemctl.log")).unwrap();
        assert!(sc.lines().count() >= 2, "{sc}");
        assert!(Timing::default().config_wait == Duration::from_secs(90));
    }

    #[test]
    fn run_sh_is_killed_at_the_lifetime_bound() {
        let w = World::new();
        let t = poller(&w, "blut-gha-alpha-1-8", "X", 0o600);
        let mut a = w.args("blut-gha-alpha-1-8");
        a.max_job_secs = 1;
        std::fs::write(w.root.join("work/1/sleep"), "30").unwrap();
        let (code, log) = run_with(&w, &a, fast());
        t.join().unwrap();
        assert_eq!(code, EXIT_TIMEOUT, "{log}");
        assert!(log.contains("KILLING run.sh"), "{log}");
    }

    #[test]
    fn run_sh_exit_codes_pass_through() {
        let w = World::new();
        let t = poller(&w, "blut-gha-alpha-1-9", "X", 0o600);
        std::fs::write(w.root.join("work/1/exit"), "3").unwrap();
        let (code, _) = run_with(&w, &w.args("blut-gha-alpha-1-9"), fast());
        t.join().unwrap();
        assert_eq!(code, 3);
    }
}
