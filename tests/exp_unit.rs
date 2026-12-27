// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Package EX-launch (BLUT 0.4): the detached driver unit of a trial
//! (`blut::exp::unit::spawn_driver`), against the systemd-run shim
//! (tests/fixtures/exp/systemd-run-shim.sh). Nothing is started.
//!
//! The argv goldens are per systemd release, each selected by the version the
//! shim reports: 256 passes variables by name and turns expansion off, 252
//! passes them by name and escapes `$`, 249 passes them by value and escapes
//! `$`. Paths are written as `<root>` (the sandbox) and `<exe>` (this test
//! binary). There is no bless switch; a mismatch prints the actual text.
//!
//! A live run against the user's systemd is not here: it is the package's
//! host verification, and needs `BLUT_REQUIRE_SYSTEMD_LIVE=1`.
#![cfg(target_os = "linux")]

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use blut::exp::unit::{SpawnResult, driver_unit_name, spawn_driver};
use blut_types::admission::QueueClass;

/// One test at a time: the cases share the process environment.
static ENV_LOCK: Mutex<()> = Mutex::new(());

const EXP: &str = "exp-launch-golden";
const TRIAL: &str = "t-0001$x";

/// The broker config of the slice cases.
const SLICES: &str = "[queue.slices]\nbatch = \"blut-batch.slice\"\n";

struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(String, Option<OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    /// A sandbox whose shim reports systemd `version`, and whose
    /// `broker.toml` is `broker` (`None`: no file).
    fn new(version: u32, broker: Option<&str>) -> Self {
        let lock = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let mut sandbox = Self {
            dir,
            saved: Vec::new(),
            _lock: lock,
        };
        let root = sandbox.path().to_path_buf();
        std::fs::create_dir_all(root.join("experiments").join(EXP)).unwrap();
        std::fs::write(
            root.join("experiments").join(EXP).join("experiment.toml"),
            "# a placeholder: the driver unit only needs its directory\n",
        )
        .unwrap();
        if let Some(text) = broker {
            std::fs::write(root.join("broker.toml"), text).unwrap();
        }
        // Nothing of the caller's environment reaches a golden.
        let inherited: Vec<String> = std::env::vars_os()
            .filter_map(|(name, _)| name.into_string().ok())
            .filter(|name| name.starts_with("LAMU_CACHE_") || name.starts_with("BLUT_CACHE_"))
            .chain(
                [
                    "BLUT_ACTOR",
                    "BLUT_MODEL_GOVERNED_ALIASES",
                    "BLUT_TRAIN_DATA_DIR",
                    "BLUT_TRAIN_JOBS_DIR",
                ]
                .into_iter()
                .map(String::from),
            )
            .collect();
        for name in inherited {
            sandbox.set(&name, None);
        }
        let shim = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/exp/systemd-run-shim.sh");
        for (key, rel) in [
            ("HOME", "home"),
            ("XDG_DATA_HOME", "xdg-data"),
            ("XDG_CONFIG_HOME", "xdg-config"),
            ("XDG_CACHE_HOME", "xdg-cache"),
            ("XDG_STATE_HOME", "xdg-state"),
            ("LAMU_TRAIN_DATA_DIR", "data"),
            ("LAMU_TRAIN_JOBS_DIR", "jobs"),
            ("BLUT_REGISTRY_DB", "registry.db"),
            ("BLUT_EXP_STATE_DIR", "exp"),
            ("BLUT_EXP_DIR", "experiments"),
            ("BLUT_CODE_DIR", "code"),
            ("BLUT_COOKBOOKS_FILE", "cookbooks.json"),
            ("BLUT_ADMISSION_DIR", "admission"),
            ("BLUT_BROKER_CONFIG", "broker.toml"),
            ("LAMU_CACHE_DIR", "lamu-cache"),
            ("SHIM_DIR", "shim"),
        ] {
            sandbox.set(key, Some(root.join(rel).as_os_str()));
        }
        sandbox.set("PATH", Some(OsStr::new("/usr/bin:/bin")));
        sandbox.set(
            "SHIM_SYSTEMD_VERSION",
            Some(OsStr::new(&version.to_string())),
        );
        sandbox.set("BLUT_SYSTEMD_RUN", Some(shim.as_os_str()));
        sandbox.set("BLUT_SYSTEMCTL", Some(shim.as_os_str()));
        // Never forwarded: the nested-lease markers and a credential.
        sandbox.set("BLUT_PARENT_LEASE", Some(OsStr::new("lease-of-the-caller")));
        sandbox.set(
            "BLUT_PARENT_JOB",
            Some(OsStr::new("20261212-000000-000000009")),
        );
        sandbox.set("HF_TOKEN", Some(OsStr::new("hf_not_a_real_token")));
        sandbox
    }

    fn set(&mut self, key: &str, value: Option<&OsStr>) {
        self.saved.push((key.to_string(), std::env::var_os(key)));
        // SAFETY: ENV_LOCK serializes every env mutation in this binary.
        unsafe {
            match value {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }

    /// Every systemd-run call the shim recorded, one argument per line,
    /// with the sandbox and this binary's paths replaced.
    fn calls(&self) -> Vec<String> {
        let text =
            std::fs::read_to_string(self.path().join("shim").join("calls")).unwrap_or_default();
        let exe = std::env::current_exe().unwrap();
        let text = text
            .replace(&exe.display().to_string(), "<exe>")
            .replace(&self.path().display().to_string(), "<root>");
        text.split("--end--\n")
            .filter(|call| !call.is_empty())
            .map(String::from)
            .collect()
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..).rev() {
            // SAFETY: ENV_LOCK is still held.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

/// The unit, then each part of the argv that differs by release.
fn golden(unit: &str, setenv: &str, expand: &str, trial_arg: &str) -> String {
    format!(
        "--user
--collect
--unit={unit}
--description=blut trial {TRIAL} of experiment {EXP}
--slice=blut-batch.slice
-p
Restart=on-failure
-p
RestartSec=30
-p
StartLimitIntervalSec=1h
-p
StartLimitBurst=3
-p
TimeoutStopSec=60
-p
OOMScoreAdjust=500
-p
OOMPolicy=kill
{setenv}{expand}--working-directory=<root>/experiments/{EXP}
--
<exe>
exp
trial
run
{EXP}
{trial_arg}
"
    )
}

/// The forwarded names in order, each with `value(name)` appended.
fn setenv(value: impl Fn(&str, &str) -> String) -> String {
    [
        ("PATH", "/usr/bin:/bin"),
        ("HOME", "<root>/home"),
        ("LAMU_TRAIN_DATA_DIR", "<root>/data"),
        ("LAMU_TRAIN_JOBS_DIR", "<root>/jobs"),
        ("BLUT_REGISTRY_DB", "<root>/registry.db"),
        ("BLUT_EXP_STATE_DIR", "<root>/exp"),
        ("BLUT_EXP_DIR", "<root>/experiments"),
        ("BLUT_ADMISSION_DIR", "<root>/admission"),
        ("BLUT_BROKER_CONFIG", "<root>/broker.toml"),
        ("XDG_DATA_HOME", "<root>/xdg-data"),
        ("XDG_CONFIG_HOME", "<root>/xdg-config"),
        ("XDG_STATE_HOME", "<root>/xdg-state"),
        ("XDG_CACHE_HOME", "<root>/xdg-cache"),
        ("BLUT_CODE_DIR", "<root>/code"),
        ("BLUT_COOKBOOKS_FILE", "<root>/cookbooks.json"),
        ("LAMU_CACHE_DIR", "<root>/lamu-cache"),
    ]
    .into_iter()
    .map(|(name, val)| format!("--setenv={name}{}\n", value(name, val)))
    .collect()
}

fn assert_text(name: &str, expected: &str, actual: &str) {
    assert!(
        expected == actual,
        "{name} differs.\n--- expected\n{expected}\n--- actual\n{actual}"
    );
}

#[test]
fn argv_goldens_by_systemd_release() {
    let unit = driver_unit_name(EXP, TRIAL);
    let by_name = setenv(|_, _| String::new());
    let by_value = setenv(|_, value| format!("={value}"));
    let cases = [
        (
            256,
            golden(&unit, &by_name, "--expand-environment=no\n", "t-0001$x"),
        ),
        (252, golden(&unit, &by_name, "", "t-0001$$x")),
        (249, golden(&unit, &by_value, "", "t-0001$$x")),
    ];
    for (version, expected) in cases {
        let sandbox = Sandbox::new(version, Some(SLICES));
        let result = spawn_driver(EXP, TRIAL, 2, QueueClass::Batch).unwrap();
        assert_eq!(
            result,
            SpawnResult::Spawned { unit: unit.clone() },
            "systemd {version}"
        );
        let calls = sandbox.calls();
        assert_eq!(calls.len(), 1, "systemd {version}: {calls:?}");
        assert_text(&format!("systemd {version}"), &expected, &calls[0]);
        for never in [
            "BLUT_PARENT_LEASE",
            "BLUT_PARENT_JOB",
            "HF_TOKEN",
            "--pipe",
            "--wait",
        ] {
            assert!(!calls[0].contains(never), "systemd {version}: {never}");
        }
    }
}

#[test]
fn the_slice_is_given_only_when_the_class_has_one() {
    {
        let sandbox = Sandbox::new(256, None);
        spawn_driver(EXP, "t-1", 0, QueueClass::Batch).unwrap();
        let calls = sandbox.calls();
        assert!(!calls[0].contains("--slice"), "{}", calls[0]);
        assert!(calls[0].contains("StartLimitBurst=1\n"), "{}", calls[0]);
    }
    {
        let sandbox = Sandbox::new(256, Some(SLICES));
        spawn_driver(EXP, "t-2", 1, QueueClass::Interactive).unwrap();
        let calls = sandbox.calls();
        assert!(
            !calls[0].contains("--slice"),
            "no interactive slice: {}",
            calls[0]
        );
    }
    {
        let sandbox = Sandbox::new(256, Some(SLICES));
        spawn_driver(EXP, "t-3", 1, QueueClass::Batch).unwrap();
        let calls = sandbox.calls();
        assert!(
            calls[0].contains("--slice=blut-batch.slice\n"),
            "{}",
            calls[0]
        );
    }
}

#[test]
fn a_second_spawn_of_a_live_trial_is_already_live() {
    let sandbox = Sandbox::new(256, Some(SLICES));
    let unit = driver_unit_name(EXP, "t-9");
    assert_eq!(
        spawn_driver(EXP, "t-9", 2, QueueClass::Batch).unwrap(),
        SpawnResult::Spawned { unit: unit.clone() }
    );
    assert_eq!(
        spawn_driver(EXP, "t-9", 2, QueueClass::Batch).unwrap(),
        SpawnResult::AlreadyLive { unit: unit.clone() }
    );
    assert_eq!(sandbox.calls().len(), 1, "the second spawn started nothing");
    assert!(
        sandbox.path().join("shim/units").join(&unit).exists(),
        "the shim recorded the unit"
    );
    // Another trial of the same experiment is its own unit.
    assert!(matches!(
        spawn_driver(EXP, "t-10", 2, QueueClass::Batch).unwrap(),
        SpawnResult::Spawned { .. }
    ));
}

#[test]
fn unit_names_are_sanitised_and_capped() {
    let long = format!("t-{}", "x/".repeat(200));
    let unit = driver_unit_name(EXP, &long);
    assert!(unit.starts_with("blut-trial-"), "{unit}");
    assert!(unit.len() <= 100, "{} chars: {unit}", unit.len());
    assert!(
        unit.chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_'),
        "{unit}"
    );
    assert_ne!(unit, driver_unit_name(EXP, &format!("{long}y")));
    assert_eq!(unit, driver_unit_name(EXP, &long), "deterministic");
}

#[test]
fn an_experiment_without_a_spec_starts_nothing() {
    let sandbox = Sandbox::new(256, None);
    let err = spawn_driver("no-such-exp", "t-1", 1, QueueClass::Batch).unwrap_err();
    assert!(format!("{err:#}").contains("no-such-exp"), "{err:#}");
    assert!(sandbox.calls().is_empty());
    for bad in ["", "-rf"] {
        assert!(
            spawn_driver(EXP, bad, 1, QueueClass::Batch).is_err(),
            "{bad:?}"
        );
    }
    assert!(sandbox.calls().is_empty());
}
