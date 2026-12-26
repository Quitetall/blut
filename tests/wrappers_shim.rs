// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The contrib wrapper templates (`contrib/wrappers`, 0.4 scheduling track,
//! S5-shims): `heavy` over `blut run`, `oneoff`, and `interlock.sh` over
//! `blut queue rules`.
//!
//! `harness = false`: `main` runs the cases itself, and acts as `blut` when
//! `BLUT_TRAMPOLINE=1` (it calls `blut::cli::run_from`). The engine has no
//! `[[bin]]`, so a `blut` script on the sandbox's `PATH` execs this binary,
//! and the shims reach the real engine through it.
//!
//! Every case runs the shims as child processes with a cleared environment:
//! HOME, the XDG dirs, the job, registry, experiment and admission dirs and
//! `broker.toml` all live in a temp dir, containment is off, and no user
//! manager is reachable. The cases need bash, flock and a POSIX sh, so they
//! run on Linux only; elsewhere `main` reports them skipped.

use std::ffi::OsString;

fn main() {
    if std::env::var_os("BLUT_TRAMPOLINE").is_some_and(|v| v == "1") {
        trampoline();
    }
    #[cfg(target_os = "linux")]
    linux::run_cases();
    #[cfg(not(target_os = "linux"))]
    println!("wrappers_shim: the cases run on Linux only\n\ntest result: ok. 0 passed; 0 failed");
}

/// Act as `blut`: run the CLI on this process's arguments and exit with its
/// code.
fn trampoline() -> ! {
    let args: Vec<OsString> = std::env::args_os().collect();
    let result = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("a tokio runtime")
        .block_on(blut::cli::run_from(blut::framework::Catalog::new(), args));
    match result {
        Ok(()) => std::process::exit(0),
        Err(err) => {
            eprintln!("Error: {err:#}");
            std::process::exit(blut::cli::exit_code_of(&err));
        }
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use std::collections::BTreeMap;
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::path::{Path, PathBuf};
    use std::process::{Child, Command, ExitStatus, Stdio};
    use std::time::{Duration, Instant};

    type Case = (&'static str, fn());

    /// Extra environment variables of one wrapper call.
    type Vars<'a> = &'a [(&'a str, &'a str)];

    const CASES: &[Case] = &[
        (
            "stub_default_is_ci_with_retention_and_log_cap",
            stub_default,
        ),
        ("stub_pool_matrix", stub_pool_matrix),
        (
            "stub_oneoff_slots_needed_takes_the_blut_path",
            stub_oneoff_slots_needed,
        ),
        (
            "stub_slots_below_default_runs_the_legacy_body",
            stub_slots_below_default,
        ),
        ("stub_legacy_fallbacks", stub_legacy_fallbacks),
        ("stub_exit_75_passes_through", stub_exit_75),
        ("stub_incremental_rules_are_kept", stub_incremental),
        ("stub_no_denied_name_reaches_the_argv", stub_denied_names),
        ("stub_oneoff_sets_tmpdir_and_incremental", stub_oneoff_env),
        ("env_reaches_the_command_through_blut", env_through_blut),
        ("legacy_body_in_a_node_writes_the_held_marker", held_marker),
        ("parity_default_4tb_runs_two_at_a_time", parity_default_two),
        ("parity_hpr_slots_4_runs_four_at_a_time", parity_hpr_four),
        ("parity_a_raw_flock_counts", parity_raw_flock),
        (
            "parity_legacy_oneoff_and_raw_slot2_never_deadlock",
            parity_legacy_oneoff,
        ),
        ("interlock_parity_on_synthetic_readings", interlock_parity),
    ];

    /// Run the cases the arguments select (a substring filter, as libtest).
    pub(super) fn run_cases() {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let ignored = args.iter().any(|a| a == "--ignored");
        if args.iter().any(|a| a == "--list") {
            if !ignored {
                for (name, _) in CASES {
                    println!("{name}: test");
                }
            }
            return;
        }
        if ignored {
            println!("\nrunning 0 tests\n\ntest result: ok. 0 passed; 0 failed; 0 ignored");
            return;
        }
        let exact = args.iter().any(|a| a == "--exact");
        let filters: Vec<&String> = args.iter().filter(|a| !a.starts_with('-')).collect();
        let selected: Vec<&Case> = CASES
            .iter()
            .filter(|(name, _)| {
                filters.is_empty()
                    || filters.iter().any(|f| {
                        if exact {
                            name == f
                        } else {
                            name.contains(f.as_str())
                        }
                    })
            })
            .collect();
        println!("\nrunning {} tests", selected.len());
        let mut failed = Vec::new();
        for &&(name, case) in &selected {
            let started = Instant::now();
            let ok = std::panic::catch_unwind(case).is_ok();
            println!(
                "test {name} ... {} ({:.1}s)",
                if ok { "ok" } else { "FAILED" },
                started.elapsed().as_secs_f64()
            );
            if !ok {
                failed.push(name);
            }
        }
        println!(
            "\ntest result: {}. {} passed; {} failed; 0 ignored; 0 measured; {} filtered out",
            if failed.is_empty() { "ok" } else { "FAILED" },
            selected.len() - failed.len(),
            failed.len(),
            CASES.len() - selected.len()
        );
        if !failed.is_empty() {
            println!("failures: {failed:?}");
            std::process::exit(101);
        }
    }

    // ── The sandbox ────────────────────────────────────────────────────────

    /// What the sandbox's `blut` on PATH is.
    #[derive(Clone, Copy, PartialEq)]
    enum Blut {
        /// `tests/wrappers/stub-blut`: records its argv and environment.
        Stub,
        /// This test binary, acting as the engine CLI.
        Trampoline,
        /// No `blut` anywhere on PATH.
        Absent,
    }

    struct Sandbox {
        dir: tempfile::TempDir,
        blut: Blut,
    }

    const STATE_DIRS: &[(&str, &str)] = &[
        ("XDG_CONFIG_HOME", "xdg-config"),
        ("XDG_DATA_HOME", "xdg-data"),
        ("XDG_STATE_HOME", "xdg-state"),
        ("XDG_CACHE_HOME", "xdg-cache"),
        ("XDG_RUNTIME_DIR", "xdg-runtime"),
        ("LAMU_TRAIN_DATA_DIR", "data"),
        ("LAMU_TRAIN_JOBS_DIR", "jobs"),
        ("LAMU_TRAIN_CACHE_DIR", "global-cache"),
        ("BLUT_REGISTRY_DB", "registry.db"),
        ("BLUT_EXP_STATE_DIR", "exp-state"),
        ("BLUT_EXP_DIR", "exp"),
        ("BLUT_ADMISSION_DIR", "admission"),
    ];

    fn repo() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    }

    fn contrib(name: &str) -> PathBuf {
        repo().join("contrib/wrappers").join(name)
    }

    fn write_exe(path: &Path, text: &str) {
        fs::write(path, text).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    }

    /// The example broker.toml without its `[queue.slices]` table: a slice
    /// needs the systemd containment backend, and the cases run without one.
    fn example_broker() -> String {
        let text = fs::read_to_string(repo().join("contrib/broker.toml.example")).unwrap();
        let slices = "[queue.slices]\nci = \"ci.slice\"\n";
        assert!(
            text.contains(slices),
            "the example maps class ci to ci.slice"
        );
        text.replace(slices, "")
    }

    /// The system PATH without any directory holding a `blut`.
    fn system_path() -> String {
        let path = std::env::var("PATH").unwrap_or_else(|_| "/usr/bin:/bin".into());
        std::env::split_paths(&path)
            .filter(|dir| !dir.join("blut").exists())
            .map(|dir| dir.display().to_string())
            .collect::<Vec<_>>()
            .join(":")
    }

    impl Sandbox {
        fn new(blut: Blut, broker: Option<&str>) -> Self {
            let dir = tempfile::tempdir().unwrap();
            let sb = Self { dir, blut };
            for sub in ["home/.local/bin", "bin", "work", "out"] {
                fs::create_dir_all(sb.path().join(sub)).unwrap();
            }
            for (_, sub) in STATE_DIRS {
                if !sub.contains('.') {
                    fs::create_dir_all(sb.path().join(sub)).unwrap();
                }
            }
            // Memory admission (P14) reads what is in use from this fixture,
            // not the host: 60 of 64 GiB free.
            fs::write(
                sb.path().join("meminfo"),
                "MemTotal:       67108864 kB\nMemAvailable:   62914560 kB\n",
            )
            .unwrap();
            // oneoff and priority-build exec $HOME/.local/bin/heavy.
            std::os::unix::fs::symlink(contrib("heavy"), sb.path().join("home/.local/bin/heavy"))
                .unwrap();
            if let Some(text) = broker {
                fs::write(sb.broker(), text).unwrap();
            }
            match blut {
                Blut::Stub => write_exe(
                    &sb.path().join("bin/blut"),
                    &fs::read_to_string(repo().join("tests/wrappers/stub-blut")).unwrap(),
                ),
                Blut::Trampoline => {
                    let exe = std::env::current_exe().unwrap();
                    write_exe(
                        &sb.path().join("bin/blut"),
                        &format!(
                            "#!/bin/sh\nBLUT_TRAMPOLINE=1 exec '{}' \"$@\"\n",
                            exe.display()
                        ),
                    );
                }
                Blut::Absent => {}
            }
            sb
        }

        fn path(&self) -> &Path {
            self.dir.path()
        }

        fn broker(&self) -> PathBuf {
            self.path().join("broker.toml")
        }

        fn runtime(&self) -> PathBuf {
            self.path().join("xdg-runtime")
        }

        fn out(&self, name: &str) -> PathBuf {
            self.path().join("out").join(name)
        }

        /// The environment every child starts from.
        fn base_env(&self) -> BTreeMap<String, String> {
            let mut env = BTreeMap::new();
            let path = match self.blut {
                Blut::Absent => system_path(),
                _ => format!("{}:{}", self.path().join("bin").display(), system_path()),
            };
            env.insert("PATH".into(), path);
            env.insert(
                "HOME".into(),
                self.path().join("home").display().to_string(),
            );
            env.insert("LANG".into(), "C".into());
            for (key, sub) in STATE_DIRS {
                env.insert(key.to_string(), self.path().join(sub).display().to_string());
            }
            env.insert(
                "BLUT_BROKER_CONFIG".into(),
                self.broker().display().to_string(),
            );
            env.insert("BLUT_NO_CONTAIN".into(), "1".into());
            env.insert("BLUT_SYSTEMCTL".into(), "/nonexistent/systemctl".into());
            env.insert("BLUT_SYSTEMD_RUN".into(), "/nonexistent/systemd-run".into());
            env.insert("CUDA_VISIBLE_DEVICES".into(), String::new());
            env.insert(
                "BLUT_MEMINFO".into(),
                self.path().join("meminfo").display().to_string(),
            );
            env.insert("STUB_ARGV".into(), self.out("argv").display().to_string());
            env.insert("STUB_ENV".into(), self.out("env").display().to_string());
            env
        }

        /// A contrib wrapper with the base environment plus `vars`.
        fn command(&self, program: &str, vars: &[(&str, &str)], args: &[&str]) -> Command {
            let mut env = self.base_env();
            for (k, v) in vars {
                env.insert(k.to_string(), v.to_string());
            }
            let mut cmd = Command::new(contrib(program));
            cmd.env_clear()
                .envs(env)
                .args(args)
                .current_dir(self.path().join("work"))
                .stdin(Stdio::null());
            cmd
        }

        /// Run to completion: the exit code and the combined output.
        fn run(&self, program: &str, vars: &[(&str, &str)], args: &[&str]) -> (i32, String) {
            let _ = fs::remove_file(self.out("argv"));
            let _ = fs::remove_file(self.out("env"));
            let out = self
                .command(program, vars, args)
                .output()
                .expect("the wrapper starts");
            let text = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            (out.status.code().unwrap_or(-1), text)
        }

        /// Start in the background, with its output in out/<log>.log.
        fn spawn(&self, program: &str, vars: &[(&str, &str)], args: &[&str], log: &str) -> Child {
            let file = fs::File::create(self.out(&format!("{log}.log"))).unwrap();
            self.command(program, vars, args)
                .stdout(file.try_clone().unwrap())
                .stderr(file)
                .spawn()
                .expect("the wrapper starts")
        }

        /// The stub's recorded argv, when it ran.
        fn stub_argv(&self) -> Option<Vec<String>> {
            fs::read_to_string(self.out("argv"))
                .ok()
                .map(|t| t.lines().map(String::from).collect())
        }

        fn stub_env(&self) -> BTreeMap<String, String> {
            parse_env(&fs::read_to_string(self.out("env")).expect("the stub ran"))
        }

        fn log(&self, name: &str) -> String {
            fs::read_to_string(self.out(&format!("{name}.log"))).unwrap_or_default()
        }

        /// Hold `<runtime>/heavy/<file>` with flock from outside, as a raw
        /// `flock` in a CI script does, until the child is killed.
        fn raw_flock(&self, file: &str) -> Child {
            let dir = self.runtime().join("heavy");
            fs::create_dir_all(&dir).unwrap();
            let ready = self.out(&format!("{file}.ready"));
            let child = Command::new("sh")
                .arg("-c")
                .arg("exec 9>\"$1\" && flock 9 && : >\"$2\" && exec sleep 600")
                .arg("sh")
                .arg(dir.join(file))
                .arg(&ready)
                .stdin(Stdio::null())
                .spawn()
                .unwrap();
            wait_until(Duration::from_secs(10), "the raw flock", || ready.exists());
            child
        }
    }

    fn parse_env(text: &str) -> BTreeMap<String, String> {
        text.lines()
            .filter_map(|l| l.split_once('='))
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    fn wait_until(limit: Duration, what: &str, mut cond: impl FnMut() -> bool) {
        let start = Instant::now();
        while !cond() {
            assert!(start.elapsed() < limit, "timed out waiting for {what}");
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn wait_child(child: &mut Child, limit: Duration) -> ExitStatus {
        let start = Instant::now();
        loop {
            if let Some(status) = child.try_wait().unwrap() {
                return status;
            }
            if start.elapsed() > limit {
                let _ = child.kill();
                panic!("a wrapper did not exit within {limit:?}");
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// The value after `flag`, each time it appears.
    fn flag_values<'a>(argv: &'a [String], flag: &str) -> Vec<&'a str> {
        argv.windows(2)
            .filter(|w| w[0] == flag)
            .map(|w| w[1].as_str())
            .collect()
    }

    /// The deny-list of `secret_names::is_secret_env_name`.
    fn denied(name: &str) -> bool {
        let n = name.to_ascii_uppercase();
        ["GITHUB_TOKEN", "GH_TOKEN", "SSH_AUTH_SOCK"].contains(&n.as_str())
            || n.contains("PASSWORD")
            || ["_TOKEN", "_KEY", "_SECRET", "_PAT", "_DSN"]
                .iter()
                .any(|e| n.ends_with(e))
            || ["BLUT_", "ACTIONS_RUNTIME_", "ACTIONS_ID_TOKEN_"]
                .iter()
                .any(|b| n.starts_with(b))
    }

    /// A value made at run time, so no credential-shaped literal is committed.
    fn sentinel(tag: &str) -> String {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        format!("{tag}-{}-{nanos:x}", std::process::id())
    }

    fn needs(argv: &[String]) -> &str {
        flag_values(argv, "--needs")
            .first()
            .copied()
            .expect("--needs")
    }

    fn stub() -> Sandbox {
        Sandbox::new(Blut::Stub, Some(&example_broker()))
    }

    // ── The stub argv matrix ───────────────────────────────────────────────

    fn stub_default() {
        let sb = stub();
        let (code, out) = sb.run("heavy", &[], &["cargo", "build", "--release"]);
        assert_eq!(code, 0, "{out}");
        let argv = sb.stub_argv().expect("blut ran");
        assert_eq!(&argv[..3], ["run", "--class", "ci"], "{argv:?}");
        assert_eq!(needs(&argv), "pool=heavy-4tb:1,pool=heavy-4tb-default:1");
        assert_eq!(flag_values(&argv, "--wait"), ["10800s"]);
        assert_eq!(flag_values(&argv, "--retain"), ["2d"]);
        assert_eq!(flag_values(&argv, "--log-max-bytes"), ["16M"]);
        assert!(argv.iter().any(|a| a == "--attach"));
        assert!(
            !argv.iter().any(|a| a == "--freezable"),
            "the shim never sets it"
        );
        let sep = argv.iter().position(|a| a == "--").expect("--");
        assert_eq!(&argv[sep + 1..], ["cargo", "build", "--release"]);
        let env = sb.stub_env();
        assert_eq!(env.get("HEAVY_BACKEND").map(String::as_str), Some("blut"));
        assert_eq!(env.get("CARGO_INCREMENTAL").map(String::as_str), Some("0"));
        let prefixes = flag_values(&argv, "--env-pass-prefix");
        for p in [
            "CARGO_",
            "RUST",
            "CC_",
            "CXX_",
            "AR_",
            "CFLAGS_",
            "CXXFLAGS_",
            "PKG_CONFIG",
            "HEAVY_",
            "NEXTEST_",
            "SCCACHE_",
            "CUDA_",
            "ROCM_",
            "HIP_",
            "HPR_",
            "WMD_",
            "LAMQUANT_",
            "TRITIUM_",
            "GITHUB_",
            "RUNNER_",
        ] {
            assert!(prefixes.contains(&p), "prefix {p}: {prefixes:?}");
        }
        // Set names pass by name; unset ones are left out.
        let names = flag_values(&argv, "--env-pass");
        assert!(names.contains(&"XDG_RUNTIME_DIR"), "{names:?}");
        assert!(!names.contains(&"CC"), "CC is unset: {names:?}");
    }

    fn stub_pool_matrix() {
        let sb = stub();
        let default = "pool=heavy-4tb:1,pool=heavy-4tb-default:1";
        // (vars, --needs, --class, --wait)
        let cases: &[(Vars, &str, &str, &str)] = &[
            (&[("HEAVY_CLASS", "batch")], default, "batch", "10800s"),
            (
                &[("HEAVY_POOL", "wd"), ("HEAVY_WAIT", "5")],
                "pool=heavy-wd:1",
                "ci",
                "5s",
            ),
            (&[("HEAVY_SLOTS", "4")], "pool=heavy-4tb:1", "ci", "10800s"),
            (&[("HEAVY_SLOTS", "3")], "pool=heavy-4tb:1", "ci", "10800s"),
            (&[("HEAVY_SLOTS", "2")], default, "ci", "10800s"),
            (
                &[("HEAVY_POOL", "oneoff")],
                "pool=heavy-oneoff:1",
                "ci",
                "10800s",
            ),
            (
                &[("HEAVY_SLOTS_NEEDED", "3")],
                "pool=heavy-4tb:3",
                "ci",
                "10800s",
            ),
            (
                &[
                    ("HEAVY_POOL", "wd"),
                    ("HEAVY_SLOTS", "4"),
                    ("HEAVY_SLOTS_NEEDED", "1"),
                ],
                "pool=heavy-wd:1",
                "ci",
                "10800s",
            ),
        ];
        for (vars, want_needs, class, wait) in cases {
            let (code, out) = sb.run("heavy", vars, &["true"]);
            assert_eq!(code, 0, "{vars:?}: {out}");
            let argv = sb
                .stub_argv()
                .unwrap_or_else(|| panic!("{vars:?}: blut did not run"));
            assert_eq!(needs(&argv), *want_needs, "{vars:?}");
            assert_eq!(flag_values(&argv, "--class"), [*class], "{vars:?}");
            assert_eq!(flag_values(&argv, "--wait"), [*wait], "{vars:?}");
        }
        // An unknown pool still exits 2 (the kept head of the script).
        let (code, _) = sb.run("heavy", &[("HEAVY_POOL", "nvme")], &["true"]);
        assert_eq!(code, 2);
        // A bad slot count is a usage error, and runs nothing.
        let (code, out) = sb.run("heavy", &[("HEAVY_SLOTS_NEEDED", "two")], &["true"]);
        assert_eq!(code, 2, "{out}");
        assert!(sb.stub_argv().is_none());
    }

    fn stub_oneoff_slots_needed() {
        let sb = stub();
        let vars = [("HEAVY_SLOTS", "1"), ("HEAVY_SLOTS_NEEDED", "2")];
        let (code, out) = sb.run("oneoff", &vars, &["make"]);
        assert_eq!(code, 0, "{out}");
        let argv = sb.stub_argv().expect("the blut path");
        assert_eq!(needs(&argv), "pool=heavy-oneoff:2");
        assert_eq!(flag_values(&argv, "--class"), ["ci"]);
        let env = sb.stub_env();
        assert_eq!(env.get("HEAVY_BACKEND").map(String::as_str), Some("blut"));
    }

    /// The command the legacy cases run: it records HEAVY_BACKEND.
    fn record_backend(sb: &Sandbox) -> Vec<String> {
        vec![
            "sh".into(),
            "-c".into(),
            format!(
                "echo \"${{HEAVY_BACKEND-unset}}\" >'{}'",
                sb.out("legacy-ran").display()
            ),
        ]
    }

    fn assert_legacy(sb: &Sandbox, what: &str, out: &str) {
        assert!(sb.stub_argv().is_none(), "{what}: blut ran: {out}");
        let ran = fs::read_to_string(sb.out("legacy-ran"))
            .unwrap_or_else(|_| panic!("{what}: the command did not run: {out}"));
        assert_eq!(ran.trim(), "unset", "{what}: HEAVY_BACKEND stays unset");
        fs::remove_file(sb.out("legacy-ran")).unwrap();
        assert!(out.contains("slot 1 of"), "{what}: {out}");
    }

    fn stub_slots_below_default() {
        let sb = stub();
        let cmd = record_backend(&sb);
        let args: Vec<&str> = cmd.iter().map(String::as_str).collect();
        let (code, out) = sb.run("oneoff", &[("HEAVY_SLOTS", "1")], &args);
        assert_eq!(code, 0, "{out}");
        assert_legacy(&sb, "oneoff HEAVY_SLOTS=1", &out);
        assert!(out.contains("oneoff slot 1 of 1"), "{out}");
        let vars = [("HEAVY_POOL", "wd"), ("HEAVY_SLOTS", "3")];
        let (code, out) = sb.run("heavy", &vars, &args);
        assert_eq!(code, 0, "{out}");
        assert_legacy(&sb, "wd HEAVY_SLOTS=3", &out);
        // No held marker outside a blut node.
        assert!(!sb.runtime().join("heavy/held").exists());
    }

    fn stub_legacy_fallbacks() {
        let sb = stub();
        let cmd = record_backend(&sb);
        let args: Vec<&str> = cmd.iter().map(String::as_str).collect();
        // HEAVY_LEGACY=1.
        let (code, out) = sb.run("heavy", &[("HEAVY_LEGACY", "1")], &args);
        assert_eq!(code, 0, "{out}");
        assert_legacy(&sb, "HEAVY_LEGACY=1", &out);
        // No broker.toml.
        let vars = [("BLUT_BROKER_CONFIG", "/nonexistent/broker.toml")];
        let (code, out) = sb.run("heavy", &vars, &args);
        assert_eq!(code, 0, "{out}");
        assert_legacy(&sb, "no broker.toml", &out);
        // A broker.toml without this pool.
        let partial = example_broker().replace("[pools.heavy-wd]", "[pools.other-wd]");
        fs::write(sb.broker(), partial).unwrap();
        let (code, out) = sb.run("heavy", &[("HEAVY_POOL", "wd")], &args);
        assert_eq!(code, 0, "{out}");
        assert_legacy(&sb, "no heavy-wd pool", &out);
        // No heavy-4tb-default, on the 4tb default path.
        let partial = example_broker().replace("[pools.heavy-4tb-default]", "[pools.other]");
        fs::write(sb.broker(), partial).unwrap();
        let (code, out) = sb.run("heavy", &[], &args);
        assert_eq!(code, 0, "{out}");
        assert_legacy(&sb, "no heavy-4tb-default pool", &out);
        // broker.toml found through XDG_CONFIG_HOME without BLUT_BROKER_CONFIG.
        let xdg = sb.path().join("xdg-config");
        fs::create_dir_all(xdg.join("blut")).unwrap();
        fs::write(xdg.join("blut/broker.toml"), example_broker()).unwrap();
        let (code, out) = sb.run("heavy", &[("BLUT_BROKER_CONFIG", "")], &["true"]);
        assert_eq!(code, 0, "{out}");
        assert!(
            sb.stub_argv().is_some(),
            "XDG_CONFIG_HOME/blut/broker.toml: {out}"
        );
        // No blut on PATH.
        let sb = Sandbox::new(Blut::Absent, Some(&example_broker()));
        let cmd = record_backend(&sb);
        let args: Vec<&str> = cmd.iter().map(String::as_str).collect();
        let (code, out) = sb.run("heavy", &[], &args);
        assert_eq!(code, 0, "{out}");
        assert_legacy(&sb, "no blut", &out);
    }

    fn stub_exit_75() {
        let sb = stub();
        let (code, out) = sb.run("heavy", &[("STUB_EXIT", "75")], &["true"]);
        assert_eq!(code, 75, "{out}");
        let (code, out) = sb.run("oneoff", &[("STUB_EXIT", "75")], &["true"]);
        assert_eq!(code, 75, "{out}");
    }

    fn stub_incremental() {
        let sb = stub();
        let cases: &[(Vars, Option<&str>)] = &[
            (&[], Some("0")),
            (&[("HEAVY_INCREMENTAL", "1")], Some("1")),
            (
                &[("HEAVY_INCREMENTAL", "profile"), ("CARGO_INCREMENTAL", "1")],
                None,
            ),
        ];
        for (vars, want) in cases {
            let (code, out) = sb.run("heavy", vars, &["true"]);
            assert_eq!(code, 0, "{out}");
            let env = sb.stub_env();
            let got = env.get("CARGO_INCREMENTAL").map(String::as_str);
            assert_eq!(got, *want, "{vars:?}");
        }
    }

    fn stub_denied_names() {
        let sb = stub();
        let token = sentinel("tok");
        let proxy = format!("https://user:{token}@example.invalid/");
        let pass = "GITHUB_TOKEN X_TOKEN BLUT_OWN DB_PASSWORD MY_EXTRA PROXY_URL bad-name";
        let vars = [
            ("GITHUB_TOKEN", token.as_str()),
            ("X_TOKEN", token.as_str()),
            ("BLUT_OWN", "1"),
            ("DB_PASSWORD", token.as_str()),
            ("MY_EXTRA", "yes"),
            ("PROXY_URL", proxy.as_str()),
            ("HEAVY_ENV_PASS", pass),
            ("HEAVY_ENV_PASS_PREFIX", "X_ MY_"),
            ("CC", "cc"),
        ];
        let (code, out) = sb.run("heavy", &vars, &["true"]);
        assert_eq!(code, 0, "{out}");
        let argv = sb.stub_argv().unwrap();
        let names = flag_values(&argv, "--env-pass");
        assert!(
            names.contains(&"MY_EXTRA") && names.contains(&"CC"),
            "{names:?}"
        );
        assert!(
            !names.contains(&"PROXY_URL"),
            "a URL with a password: {names:?}"
        );
        assert!(!names.contains(&"bad-name"), "{names:?}");
        for arg in &argv {
            assert!(!denied(arg), "{arg} reached the argv: {argv:?}");
            assert!(
                !arg.contains(&token),
                "a credential's value reached the argv"
            );
        }
        let prefixes = flag_values(&argv, "--env-pass-prefix");
        assert!(
            prefixes.contains(&"X_") && prefixes.contains(&"MY_"),
            "{prefixes:?}"
        );
        assert!(out.contains("GITHUB_TOKEN is a credential"), "{out}");
        assert!(!out.contains(&token), "a value was printed");
    }

    fn stub_oneoff_env() {
        let sb = stub();
        let vars = [("TMPDIR", "/elsewhere"), ("HEAVY_INCREMENTAL", "profile")];
        let (code, out) = sb.run("oneoff", &vars, &["true"]);
        assert_eq!(code, 0, "{out}");
        let env = sb.stub_env();
        assert_eq!(env.get("TMPDIR").map(String::as_str), Some("/tmp"));
        assert_eq!(env.get("HEAVY_INCREMENTAL").map(String::as_str), Some("0"));
        assert_eq!(env.get("HEAVY_POOL").map(String::as_str), Some("oneoff"));
        assert_eq!(env.get("CARGO_INCREMENTAL").map(String::as_str), Some("0"));
        let build_dir = env
            .get("CARGO_BUILD_BUILD_DIR")
            .cloned()
            .unwrap_or_default();
        assert!(
            build_dir.ends_with("/.local/build/cargo/{workspace-path-hash}"),
            "{build_dir}"
        );
        let argv = sb.stub_argv().unwrap();
        assert!(flag_values(&argv, "--env-pass").contains(&"TMPDIR"));
        assert_eq!(needs(&argv), "pool=heavy-oneoff:1");
    }

    // ── Through the engine ─────────────────────────────────────────────────

    fn trampoline() -> Sandbox {
        Sandbox::new(Blut::Trampoline, Some(&example_broker()))
    }

    fn env_through_blut() {
        let sb = trampoline();
        let token = sentinel("tok");
        let dump = sb.out("command-env");
        let script = format!("env >'{}'", dump.display());
        let vars = [
            ("RUST_BACKTRACE", "1"),
            ("CC", "cc-x"),
            ("HOST_CC", "host-cc-x"),
            ("CFLAGS", "-O1"),
            ("PKG_CONFIG_PATH", "/pc"),
            ("LD_LIBRARY_PATH", "/ld"),
            ("TRITIUM_CHECK_ONLY", "1"),
            ("MY_EXTRA", "extra"),
            ("RUSTC_WRAPPER", ""),
            ("NOT_LISTED", "1"),
            ("GITHUB_TOKEN", token.as_str()),
            ("X_TOKEN", token.as_str()),
            ("HEAVY_ENV_PASS", "MY_EXTRA GITHUB_TOKEN X_TOKEN"),
            ("HEAVY_ENV_PASS_PREFIX", "X_"),
            ("HEAVY_WAIT", "60"),
        ];
        let (code, out) = sb.run("heavy", &vars, &["sh", "-c", &script]);
        assert_eq!(code, 0, "{out}");
        let text = fs::read_to_string(&dump).expect("the command ran");
        let env = parse_env(&text);
        for (name, value) in [
            ("RUST_BACKTRACE", "1"),
            ("CC", "cc-x"),
            ("HOST_CC", "host-cc-x"),
            ("CFLAGS", "-O1"),
            ("PKG_CONFIG_PATH", "/pc"),
            ("LD_LIBRARY_PATH", "/ld"),
            ("TRITIUM_CHECK_ONLY", "1"),
            ("MY_EXTRA", "extra"),
            ("RUSTC_WRAPPER", ""),
            ("HEAVY_BACKEND", "blut"),
            ("CARGO_INCREMENTAL", "0"),
        ] {
            let got = env.get(name).map(String::as_str);
            assert_eq!(got, Some(value), "{name}: {text}");
        }
        for name in ["GITHUB_TOKEN", "X_TOKEN", "NOT_LISTED", "BLUT_TRAMPOLINE"] {
            assert!(!env.contains_key(name), "{name} reached the command");
        }
        assert!(
            !text.contains(&token),
            "a credential's value reached the command"
        );
    }

    fn held_marker() {
        let sb = stub();
        let held = sb.runtime().join("heavy/held");
        let node = [
            ("HEAVY_LEGACY", "1"),
            ("BLUT_PARENT_JOB", "job-a"),
            ("BLUT_PARENT_NODE", "3"),
        ];
        // It exists while the command runs, and a normal exit removes it.
        let check = "test -n \"$(ls \"$XDG_RUNTIME_DIR/heavy/held\")\"";
        let (code, out) = sb.run("heavy", &node, &["sh", "-c", check]);
        assert_eq!(code, 0, "the marker exists while the command runs: {out}");
        assert_eq!(fs::read_dir(&held).unwrap().count(), 0, "removed on exit");
        // SIGTERM removes it, and stops the command.
        let pidfile = sb.out("child.pid");
        let script = format!("echo $$ >'{}'; exec sleep 60", pidfile.display());
        let mut child = sb.spawn("heavy", &node, &["sh", "-c", &script], "held");
        let marker = held.join(format!("job-a.3.{}", child.id()));
        wait_until(Duration::from_secs(20), "the held marker", || {
            marker.exists() && pidfile.exists()
        });
        let slot = fs::read_to_string(&marker).unwrap();
        let slot_file = sb.runtime().join("heavy/4tb-slot1");
        assert_eq!(
            slot.trim(),
            slot_file.display().to_string(),
            "it names the slot"
        );
        let command_pid = fs::read_to_string(&pidfile).unwrap().trim().to_string();
        let killed = Command::new("kill")
            .args(["-TERM", &child.id().to_string()])
            .status()
            .unwrap();
        assert!(killed.success());
        let status = wait_child(&mut child, Duration::from_secs(20));
        assert_eq!(status.code(), Some(143), "{}", sb.log("held"));
        assert!(!marker.exists(), "removed on SIGTERM");
        assert!(
            !Path::new(&format!("/proc/{command_pid}")).exists(),
            "the command stopped with heavy"
        );
    }

    fn read_count(path: &Path) -> usize {
        fs::read_to_string(path)
            .ok()
            .and_then(|t| t.trim().parse().ok())
            .unwrap_or(0)
    }

    /// Start `n` `PROGRAM sh conc.sh DIR` calls with `vars`; wait until
    /// `want` run at once, check that no more start, then release them all.
    fn parity(sb: &Sandbox, program: &str, vars: &[(&str, &str)], n: usize, want: usize) {
        let d = sb.out("conc");
        fs::create_dir_all(&d).unwrap();
        let conc = repo().join("tests/wrappers/conc.sh");
        let mut vars = vars.to_vec();
        vars.push(("HEAVY_WAIT", "120"));
        let args = ["sh", conc.to_str().unwrap(), d.to_str().unwrap()];
        let mut children: Vec<Child> = (0..n)
            .map(|i| sb.spawn(program, &vars, &args, &format!("conc{i}")))
            .collect();
        let logs = || {
            (0..n)
                .map(|i| sb.log(&format!("conc{i}")))
                .collect::<Vec<_>>()
                .join("\n---\n")
        };
        let start = Instant::now();
        while read_count(&d.join("cur")) < want {
            if start.elapsed() > Duration::from_secs(90) {
                for c in &mut children {
                    let _ = c.kill();
                }
                panic!(
                    "only {} of {want} started: {}",
                    read_count(&d.join("cur")),
                    logs()
                );
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        std::thread::sleep(Duration::from_millis(2500));
        assert_eq!(read_count(&d.join("cur")), want, "{}", logs());
        fs::write(d.join("release"), "").unwrap();
        for child in &mut children {
            let status = wait_child(child, Duration::from_secs(120));
            assert!(status.success(), "{status}: {}", logs());
        }
        assert_eq!(read_count(&d.join("max")), want, "{}", logs());
        let done = fs::read_to_string(d.join("done")).unwrap();
        assert_eq!(done.lines().count(), n);
    }

    fn parity_default_two() {
        parity(&trampoline(), "heavy", &[], 3, 2);
    }

    fn parity_hpr_four() {
        parity(&trampoline(), "heavy", &[("HEAVY_SLOTS", "4")], 5, 4);
    }

    fn parity_raw_flock() {
        let sb = trampoline();
        let mut raw = sb.raw_flock("4tb-slot1");
        parity(&sb, "heavy", &[("HEAVY_SLOTS", "4")], 4, 3);
        let _ = raw.kill();
        let _ = raw.wait();
    }

    fn parity_legacy_oneoff() {
        let sb = trampoline();
        // HPR's old fast-CI path: a raw flock of oneoff-slot2 beside
        // `HEAVY_SLOTS=1 oneoff`, which takes oneoff-slot1 in the legacy body.
        let mut raw = sb.raw_flock("oneoff-slot2");
        let d = sb.out("conc");
        fs::create_dir_all(&d).unwrap();
        let conc = repo().join("tests/wrappers/conc.sh");
        let args = ["sh", conc.to_str().unwrap(), d.to_str().unwrap()];
        let legacy_vars = [("HEAVY_SLOTS", "1"), ("HEAVY_WAIT", "60")];
        let mut legacy = sb.spawn("oneoff", &legacy_vars, &args, "legacy");
        wait_until(Duration::from_secs(30), "the legacy oneoff", || {
            read_count(&d.join("cur")) == 1
        });
        let log = sb.log("legacy");
        assert!(log.contains("oneoff slot 1 of 1"), "{log}");
        // A blut-path oneoff-exclusive waits for both slots meanwhile.
        let exclusive_vars = [
            ("HEAVY_SLOTS", "1"),
            ("HEAVY_SLOTS_NEEDED", "2"),
            ("HEAVY_WAIT", "120"),
        ];
        let mut exclusive = sb.spawn("oneoff", &exclusive_vars, &args, "exclusive");
        std::thread::sleep(Duration::from_millis(2500));
        assert_eq!(read_count(&d.join("cur")), 1);
        let log = sb.log("exclusive");
        assert!(exclusive.try_wait().unwrap().is_none(), "{log}");
        // Both finish once the raw flock goes and the legacy run ends.
        let _ = raw.kill();
        let _ = raw.wait();
        fs::write(d.join("release"), "").unwrap();
        let status = wait_child(&mut legacy, Duration::from_secs(60));
        assert!(status.success(), "{}", sb.log("legacy"));
        let status = wait_child(&mut exclusive, Duration::from_secs(120));
        assert!(status.success(), "{}", sb.log("exclusive"));
        let done = fs::read_to_string(d.join("done")).unwrap();
        assert_eq!(done.lines().count(), 2);
        assert_eq!(read_count(&d.join("max")), 1);
    }

    // ── interlock.sh ───────────────────────────────────────────────────────

    #[derive(Clone, Copy, Debug)]
    enum R {
        V(f64),
        Missing,
        Error,
    }

    #[derive(Clone, Copy, Debug)]
    struct Synth {
        ram_gib: R,
        gpu_mib: R,
        load1: R,
        cpus: f64,
        disk_work: R,
        disk_build: R,
    }

    /// The disk paths of the example's rules.
    const DISK_WORK: &str = "/home/you/.local/share/lamquant-ci-host-runner";
    const DISK_BUILD: &str = "/home/you/.local/build";

    impl Synth {
        fn ok() -> Self {
            Synth {
                ram_gib: R::V(40.0),
                gpu_mib: R::V(1500.0),
                load1: R::V(10.0),
                cpus: 32.0,
                disk_work: R::V(200.0),
                disk_build: R::V(200.0),
            }
        }

        fn json(&self) -> String {
            let r = |r: R| match r {
                R::V(v) => serde_json::json!(v),
                R::Missing => serde_json::json!({"missing": "synthetic"}),
                R::Error => serde_json::json!({"error": "synthetic"}),
            };
            let mut map = serde_json::Map::new();
            map.insert("ram_available_gib".into(), r(self.ram_gib));
            map.insert("gpu_largest_proc_mib".into(), r(self.gpu_mib));
            map.insert("load1".into(), r(self.load1));
            map.insert("cpu_count".into(), serde_json::json!(self.cpus));
            map.insert(format!("disk_free_gib:{DISK_WORK}"), r(self.disk_work));
            map.insert(format!("disk_free_gib:{DISK_BUILD}"), r(self.disk_build));
            serde_json::Value::Object(map).to_string()
        }

        /// The verdict of the shell interlock this replaces (safe = true),
        /// from its code: RAM is `MemAvailable` in whole GiB, rounded down;
        /// a missing GPU reading means no nvidia-smi; an unreadable load
        /// skips the check; disk is `df -BG`, rounded up, and a missing path
        /// is skipped.
        fn old_safe(&self) -> bool {
            let ram = matches!(self.ram_gib, R::V(v) if v.floor() >= 12.0);
            let gpu = match self.gpu_mib {
                R::V(v) => v <= 6144.0,
                R::Missing => true,
                R::Error => false,
            };
            let load = match self.load1 {
                R::V(v) => v <= self.cpus * 3.0,
                _ => true,
            };
            let disk = |r: R| match r {
                R::V(v) => v.ceil() >= 30.0,
                R::Missing => true,
                R::Error => false,
            };
            ram && gpu && load && disk(self.disk_work) && disk(self.disk_build)
        }
    }

    fn interlock(sb: &Sandbox, readings: &Path, explain: bool) -> (i32, String) {
        let r = readings.display().to_string();
        let vars = [("BLUT_ADMISSION_READINGS", r.as_str())];
        let args: &[&str] = if explain { &["--explain"] } else { &[] };
        sb.run("interlock.sh", &vars, args)
    }

    fn interlock_parity() {
        let sb = trampoline();
        let readings = sb.out("readings.json");
        let mut cases: Vec<(&str, Synth)> = vec![("all clear", Synth::ok())];
        let mut add = |name: &'static str, f: fn(&mut Synth)| {
            let mut s = Synth::ok();
            f(&mut s);
            cases.push((name, s));
        };
        add("ram 11.99", |s| s.ram_gib = R::V(11.99));
        add("ram 12", |s| s.ram_gib = R::V(12.0));
        add("ram missing", |s| s.ram_gib = R::Missing);
        add("ram error", |s| s.ram_gib = R::Error);
        add("gpu 6144", |s| s.gpu_mib = R::V(6144.0));
        add("gpu 6145", |s| s.gpu_mib = R::V(6145.0));
        add("no nvidia-smi", |s| s.gpu_mib = R::Missing);
        add("nvidia-smi fails", |s| s.gpu_mib = R::Error);
        add("load at 3x", |s| s.load1 = R::V(96.0));
        add("load over 3x", |s| s.load1 = R::V(96.5));
        add("load unreadable", |s| s.load1 = R::Missing);
        add("disk 30", |s| s.disk_work = R::V(30.0));
        add("disk 28.9", |s| s.disk_build = R::V(28.9));
        add("disk path absent", |s| s.disk_work = R::Missing);
        add("disk unreadable", |s| s.disk_build = R::Error);
        let mut held = 0;
        for (name, synth) in &cases {
            fs::write(&readings, synth.json()).unwrap();
            let want = if synth.old_safe() { 0 } else { 1 };
            held += want;
            let (code, out) = interlock(&sb, &readings, false);
            assert_eq!(code, want, "{name}: {out}");
            let (code, out) = interlock(&sb, &readings, true);
            assert_eq!(code, want, "{name} --explain: {out}");
            let verdict = if want == 0 {
                "verdict: admitted"
            } else {
                "verdict: held"
            };
            assert!(out.contains(verdict), "{name}: {out}");
            assert!(
                out.contains("runner_free_ram"),
                "--explain lists the rules: {out}"
            );
        }
        assert!(
            held >= 7 && held < cases.len() as i32,
            "both verdicts are exercised"
        );

        // Documented difference 1: `df -BG` rounds up, so the shell admitted
        // 29.5 GiB free as 30 GB; the rule compares the exact value.
        let mut s = Synth::ok();
        s.disk_work = R::V(29.5);
        assert!(s.old_safe());
        fs::write(&readings, s.json()).unwrap();
        let (code, out) = interlock(&sb, &readings, false);
        assert_eq!(code, 1, "29.5 GiB is held now: {out}");

        // Documented difference 2: without broker.toml or blut nothing can
        // be checked, so it refuses (the shell read the host itself).
        let vars = [("BLUT_BROKER_CONFIG", "/nonexistent/broker.toml")];
        let (code, out) = sb.run("interlock.sh", &vars, &["--explain"]);
        assert_eq!(code, 1);
        assert!(out.contains("WAIT -- no broker.toml"), "{out}");
        let absent = Sandbox::new(Blut::Absent, Some(&example_broker()));
        let (code, out) = absent.run("interlock.sh", &[], &["--explain"]);
        assert_eq!(code, 1);
        assert!(out.contains("WAIT -- blut is not on PATH"), "{out}");

        // Plain heavy builds (class ci, no gha-lamquant slot) are not held by
        // the interlock rules, even when every reading is bad.
        let bad = Synth {
            ram_gib: R::V(1.0),
            gpu_mib: R::Error,
            load1: R::V(1000.0),
            cpus: 1.0,
            disk_work: R::Error,
            disk_build: R::V(1.0),
        };
        fs::write(&readings, bad.json()).unwrap();
        let r = readings.display().to_string();
        let vars = [
            ("BLUT_ADMISSION_READINGS", r.as_str()),
            ("HEAVY_WAIT", "30"),
        ];
        let (code, out) = sb.run("heavy", &vars, &["true"]);
        assert_eq!(code, 0, "{out}");
    }
}
