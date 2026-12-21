// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Presence state and its admission envelope (package S2b-presence-state,
//! docs/HOST_SCHEDULING.md) through the public API and the CLI.
//!
//! The config cases are portable. Everything that touches the ledger, the
//! state files or the CLI is Linux only: it pins every state directory, the
//! broker config and `PATH` into a temp dir, runs with a `systemctl` that
//! does not exist, and writes `presence.json` by hand (the presence tick is
//! package S2c). The CLI output cases re-execute this test binary (its
//! ignored `cli_child` test) so the output can be read.

use blut::config::broker::BrokerConfig;

fn parse(text: &str) -> Result<BrokerConfig, String> {
    toml::from_str::<BrokerConfig>(text).map_err(|e| e.to_string())
}

/// Where every `[presence]` refusal points.
const DOCS: &str = "docs/HOST_SCHEDULING.md, S2b-presence-state";
const OWNER_DECISION_1: &str = "owner decision 1 of 2026-12-10";

#[test]
fn freeze_refusals_name_owner_decision_1() {
    for (text, want) in [
        (
            "[presence.freeze]\nclasses = [\"ci\"]\n",
            "only batch work may be frozen",
        ),
        (
            "[presence.freeze]\nclasses = [\"batch\", \"interactive\"]\n",
            "only batch work may be frozen",
        ),
        (
            "[presence.pressure]\nsignals = [{ psi = { cgroup = \"session.slice\", \
             resource = \"memory\" }, above = 5 }]\n",
            "never memory or io",
        ),
        (
            "[presence.pressure]\nsignals = [{ psi = { resource = \"io\", kind = \"full\" }, \
             above = 5 }]\n",
            "never memory or io",
        ),
        (
            "[presence.freeze]\nclasses = [\"batch\"]\non_overdue = \"requeue\"\n",
            "thawing is the only overdue action",
        ),
    ] {
        let err = parse(text).expect_err(text);
        assert!(err.contains(want), "{text}: {err}");
        assert!(err.contains(OWNER_DECISION_1), "{text}: {err}");
        assert!(err.contains(DOCS), "{text}: {err}");
    }
}

#[test]
fn other_unknown_keys_are_refused() {
    for (text, key) in [
        ("[presence]\nprofile = \"desk\"\n", "profile"),
        ("[presence]\naway_idle = 900\n", "away_idle"),
        ("[presence.pressure]\nhot = 2\n", "hot"),
        (
            "[presence.profiles.present]\nclasess = [\"ci\"]\n",
            "clasess",
        ),
        (
            "[presence.profiles.present]\nclasses = [\"batch\"]\n\
             [presence.profiles.present.batch]\ncpus = 2\n",
            "cpus",
        ),
        ("[presence.freeze]\nrequeue = true\n", "requeue"),
        (
            "[presence]\npresent_if = [{ metric = \"load1\", below = 1 }]\n",
            "below",
        ),
    ] {
        let err = parse(text).expect_err(text);
        assert!(
            err.contains(&format!("unknown field `{key}`")),
            "{text}: {err}"
        );
        assert!(err.contains(DOCS), "{text}: {err}");
    }
    // A profile other than present and away exists only for a trigger
    // (PT-GAME).
    let text = "[presence.profiles.lunch]\nclasses = [\"ci\"]\n";
    let err = parse(text).expect_err(text);
    assert!(
        err.contains("no trigger selects the profile `lunch`"),
        "{text}: {err}"
    );
    assert!(err.contains(DOCS), "{text}: {err}");
}

#[test]
fn an_empty_presence_table_is_off_and_a_typed_one_parses() {
    assert!(!parse("").unwrap().presence.is_enabled());
    assert!(!parse("[presence]\n").unwrap().presence.is_enabled());
    let cfg = parse(
        r#"
[presence]
tick_secs = 10
remote_is_present = true
present_if = [{ metric = { command = { argv = ["sh", "-c", "echo 0"] } } }]

[presence.pressure]
signals = [{ psi = { cgroup = "session.slice/plasma-kwin_wayland.service", resource = "cpu" }, above = 10 }]

[presence.profiles.present]
classes = ["ci", "batch"]
cpu = 16
ram = "24G"
gpu = 1
gpu_hold = { metric = "gpu_used_mib", above = 2048 }

[presence.profiles.present.batch]
gpu = 0

[presence.freeze]
classes = ["batch"]
"#,
    )
    .unwrap();
    let p = &cfg.presence;
    assert!(p.is_enabled());
    // cpu and ram are participation caps on BLUT's slice (PT-CAP), gpu
    // stays an admission cap.
    assert!(p.present.slice_caps.cpu.is_some());
    assert_eq!(p.present.slice_caps.ram_bytes, Some(24 << 30));
    assert_eq!(p.present.caps.cpu_millis, None);
    assert_eq!(p.present.caps.gpu, Some(1));
    assert_eq!(p.freeze.max_freeze_secs, 1800);
    assert!(p.away.classes.is_empty(), "the away profile caps nothing");
}

#[cfg(target_os = "linux")]
mod host {
    use std::collections::BTreeSet;
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::sync::{Arc, Mutex};

    use blut::broker::host_admission::{AdmissionQuery, HostAdmission, HostLease, HostVerdict};
    use blut_types::admission::{HoldKind, HoldReason, QueueClass};
    use blut_types::sched::{LeaseParentRef, TicketMeta};
    use serde_json::{Value, json};

    /// One test at a time: the cases share the process environment.
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    const CLI_ENV: &str = "BLUT_PRESENCE_TEST_CLI";

    const SEAMS: [&str; 4] = [
        "BLUT_LOGINCTL",
        "BLUT_PROC_PRESSURE",
        "BLUT_CGROUP_ROOT",
        "BLUT_SYSFS_ROOT",
    ];

    /// Holds the test lock and points every state directory, the broker
    /// config, `PATH` and the boot id into a temp dir, with no seam variable
    /// set; restores the environment on drop.
    struct Sandbox {
        dir: tempfile::TempDir,
        saved: Vec<(String, Option<std::ffi::OsString>)>,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl Sandbox {
        fn new(broker: Option<&str>) -> Self {
            let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
            let dir = tempfile::tempdir().unwrap();
            let mut sb = Self {
                dir,
                saved: Vec::new(),
                _lock: lock,
            };
            let root = sb.path().to_path_buf();
            for (key, sub) in [
                ("BLUT_ADMISSION_DIR", "admission"),
                ("LAMU_TRAIN_JOBS_DIR", "jobs"),
                ("LAMU_TRAIN_DATA_DIR", "data"),
                ("XDG_DATA_HOME", "xdg-data"),
                ("XDG_CACHE_HOME", "xdg-cache"),
                ("XDG_CONFIG_HOME", "xdg-config"),
                ("XDG_STATE_HOME", "xdg-state"),
                ("XDG_RUNTIME_DIR", "xdg-runtime"),
                ("HOME", "home"),
                ("BLUT_EXP_STATE_DIR", "exp-state"),
                ("BLUT_EXP_DIR", "exp"),
            ] {
                std::fs::create_dir_all(root.join(sub)).unwrap();
                sb.set(key, root.join(sub));
            }
            sb.set("BLUT_REGISTRY_DB", root.join("registry.db"));
            sb.set("BLUT_BROKER_CONFIG", root.join("broker.toml"));
            sb.set("BLUT_BOOT_ID", "boot-1");
            sb.set("BLUT_SYSTEMCTL", root.join("no-systemctl"));
            sb.set("BLUT_SYSTEMD_RUN", root.join("no-systemd-run"));
            sb.set("CUDA_VISIBLE_DEVICES", "");
            for key in SEAMS {
                sb.unset(key);
            }
            sb.unset("BLUT_ADMISSION_READINGS");
            if let Some(text) = broker {
                std::fs::write(root.join("broker.toml"), text).unwrap();
            }
            sb
        }

        fn path(&self) -> &Path {
            self.dir.path()
        }

        fn admission(&self) -> PathBuf {
            self.path().join("admission")
        }

        fn remember(&mut self, key: &str) {
            if !self.saved.iter().any(|(k, _)| k == key) {
                self.saved.push((key.to_string(), std::env::var_os(key)));
            }
        }

        fn set(&mut self, key: &str, value: impl AsRef<std::ffi::OsStr>) {
            self.remember(key);
            // SAFETY: TEST_LOCK serializes every env mutation in this binary.
            unsafe { std::env::set_var(key, value) };
        }

        fn unset(&mut self, key: &str) {
            self.remember(key);
            // SAFETY: as above.
            unsafe { std::env::remove_var(key) };
        }

        /// A fresh ledger layer, as one blut process builds it.
        fn ledger(&self) -> Arc<dyn HostAdmission> {
            let cfg = blut::config::broker::load().expect("broker.toml parses");
            blut::broker::ledger::admission(&cfg).expect("a broker.toml enables the ledger")
        }

        /// Write `presence.json` as a tick would, ticked now.
        fn presence(&self, state: &str, extra: Value) {
            let mut body = json!({
                "schema": "blut.presence/v1",
                "state": state,
                "since_unix_ms": now_ms(),
                "tick_unix_ms": now_ms(),
                "source": "live",
            });
            for (k, v) in extra.as_object().cloned().unwrap_or_default() {
                body[k] = v;
            }
            std::fs::write(
                self.admission().join("presence.json"),
                serde_json::to_vec_pretty(&body).unwrap(),
            )
            .unwrap();
        }

        /// Every path under the sandbox, relative to it.
        fn tree(&self) -> BTreeSet<String> {
            fn walk(root: &Path, dir: &Path, out: &mut BTreeSet<String>) {
                for entry in std::fs::read_dir(dir).unwrap().flatten() {
                    let path = entry.path();
                    out.insert(path.strip_prefix(root).unwrap().display().to_string());
                    if path.is_dir() {
                        walk(root, &path, out);
                    }
                }
            }
            let mut out = BTreeSet::new();
            walk(self.path(), self.path(), &mut out);
            out
        }
    }

    impl Drop for Sandbox {
        fn drop(&mut self) {
            for (key, value) in self.saved.drain(..).rev() {
                // SAFETY: TEST_LOCK is still held.
                unsafe {
                    match value {
                        Some(value) => std::env::set_var(key, value),
                        None => std::env::remove_var(key),
                    }
                }
            }
        }
    }

    fn now_ms() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64
    }

    /// Preemptible (PT-GPU): the profiles cap GPUs while present only, so
    /// GPU work that cannot checkpoint and exit would be refused.
    fn query(job: &str, needs: &str, class: QueueClass) -> AdmissionQuery {
        AdmissionQuery::new(job, 0, "toy")
            .with_needs(needs.parse().expect("needs parse"))
            .with_class(class)
            .with_meta(TicketMeta::new().with_preemptible(true))
    }

    /// One poll: the lease, or the holds.
    fn poll(
        ledger: &Arc<dyn HostAdmission>,
        q: &AdmissionQuery,
    ) -> Result<HostLease, Vec<HoldReason>> {
        ledger.enqueue(q);
        match ledger.try_admit(q, &[]) {
            HostVerdict::Admit(lease) => Ok(lease),
            HostVerdict::Hold(holds) => Err(holds),
            other => panic!("{}: {other:?}", q.job_id),
        }
    }

    fn admit(ledger: &Arc<dyn HostAdmission>, q: &AdmissionQuery) -> HostLease {
        poll(ledger, q).unwrap_or_else(|holds| panic!("{} held: {holds:?}", q.job_id))
    }

    /// Poll once, expecting a hold, and return the presence holds the
    /// ticket records (what `queue status` shows). The verdict itself carries
    /// the ledger's own holds (`queue.order`); the presence holds are the
    /// external ones the ticket keeps its place with.
    fn held(ledger: &Arc<dyn HostAdmission>, q: &AdmissionQuery) -> Vec<HoldReason> {
        if let Ok(lease) = poll(ledger, q) {
            panic!("{} was admitted: {lease:?}", q.job_id);
        }
        presence_holds(&q.job_id)
    }

    fn presence_holds(job: &str) -> Vec<HoldReason> {
        let entries = blut::broker::ledger::queue_entries().unwrap();
        let ticket = entries
            .iter()
            .find(|e| e.job_id == job)
            .unwrap_or_else(|| panic!("no ticket of {job}: {entries:?}"));
        ticket
            .holds
            .iter()
            .filter(|h| h.kind == HoldKind::Presence)
            .cloned()
            .collect()
    }

    fn rules(holds: &[HoldReason]) -> Vec<String> {
        holds.iter().map(|h| h.rule.clone()).collect()
    }

    /// `[queue].capacity` and a present profile capping the GPUs of ci and
    /// batch at one. Since PT-CAP the envelope's only admission cap is the
    /// GPU: `cpu` and `ram` are participation caps on BLUT's slice
    /// (tests/participation_caps.rs), so the cases here hold on `gpu`.
    fn broker(cpu: u32, gpu: u32) -> String {
        format!(
            "[queue]\ncapacity = {{ cpu = {cpu}, ram = \"16G\", gpu = {gpu} }}\n\n\
             [presence]\ntick_secs = 10\n\n\
             [presence.profiles.present]\nclasses = [\"ci\", \"batch\"]\ngpu = 1\n\
             gpu_hold = {{ metric = \"gpu_used_mib\", above = 2048 }}\n"
        )
    }

    // ── The ledger envelope ─────────────────────────────────────────────

    #[test]
    fn while_present_ci_and_batch_are_capped_and_interactive_is_not() {
        let sb = Sandbox::new(Some(&broker(8, 4)));
        sb.presence("present", json!({}));
        let ledger = sb.ledger();
        let ci = admit(&ledger, &query("ci-a", "gpu=1", QueueClass::Ci));
        for (job, class) in [("batch-b", QueueClass::Batch), ("ci-c", QueueClass::Ci)] {
            let holds = held(&ledger, &query(job, "gpu=1", class));
            assert_eq!(rules(&holds), ["presence.gpu"], "{job}");
            let hold = &holds[0];
            assert_eq!(hold.kind, HoldKind::Presence);
            assert_eq!((hold.current, hold.limit), (Some(1.0), Some(1.0)));
            assert!(
                hold.to_string()
                    .contains("present (live): the present profile caps ci, batch"),
                "{hold}"
            );
        }
        let interactive = admit(&ledger, &query("int-d", "gpu=2", QueueClass::Interactive));
        drop((ci, interactive));
    }

    #[test]
    fn flipping_to_away_admits_the_held_ticket_at_its_next_poll() {
        let sb = Sandbox::new(Some(&broker(8, 4)));
        sb.presence("present", json!({}));
        let ledger = sb.ledger();
        let q = query("batch-a", "gpu=2", QueueClass::Batch);
        assert_eq!(rules(&held(&ledger, &q)), ["presence.gpu"]);
        // The same process, no restart: the next poll reads the new state.
        sb.presence("away", json!({}));
        drop(admit(&ledger, &q));
    }

    #[test]
    fn a_presence_hold_reserves_nothing() {
        let sb = Sandbox::new(Some(&broker(4, 2)));
        sb.presence("present", json!({}));
        let ledger = sb.ledger();
        let big = query("batch-big", "gpu=2", QueueClass::Batch);
        assert_eq!(rules(&held(&ledger, &big)), ["presence.gpu"]);
        // Filed later and smaller: it would wait behind a reservation of 2
        // GPUs on 2, but a presence hold reserves nothing.
        let small = admit(&ledger, &query("batch-small", "gpu=1", QueueClass::Batch));
        drop(small);
    }

    #[test]
    fn a_nested_ticket_is_never_presence_held() {
        let sb = Sandbox::new(Some(&broker(8, 4)));
        sb.presence("present", json!({}));
        let ledger = sb.ledger();
        let nested = query("child", "gpu=3", QueueClass::Batch)
            .with_parent(Some(LeaseParentRef::new("lease-1", "parent", 0)));
        if let Ok(lease) = poll(&ledger, &nested) {
            drop(lease);
        } else {
            let holds = presence_holds("child");
            assert!(holds.is_empty(), "a nested ticket: {holds:?}");
        }
        // The same ticket without a parent is held.
        assert_eq!(
            rules(&held(&ledger, &query("top", "gpu=3", QueueClass::Batch))),
            ["presence.gpu"]
        );
    }

    #[test]
    fn gpu_hold_applies_only_while_present() {
        let sb = Sandbox::new(Some(&broker(8, 1)));
        let ledger = sb.ledger();
        let gpu = query("gpu-a", "gpu=1", QueueClass::Batch);
        sb.presence("present", json!({ "gpu_reading": 4096.0 }));
        let holds = held(&ledger, &gpu);
        assert_eq!(rules(&holds), ["presence.gpu"]);
        assert!(
            holds[0]
                .to_string()
                .contains("desktop GPU application uses 4096MiB"),
            "{}",
            holds[0]
        );
        // CPU work of the same class is not held by it.
        drop(admit(&ledger, &query("cpu-b", "cpu=1", QueueClass::Batch)));
        // Away, the same reading holds nothing.
        sb.presence("away", json!({ "gpu_reading": 4096.0 }));
        drop(admit(&ledger, &gpu));
        // Present with a quiet GPU holds nothing either.
        sb.presence("present", json!({ "gpu_reading": 300.0 }));
        drop(admit(&ledger, &gpu));
    }

    #[test]
    fn a_seam_record_reads_as_unknown_in_a_process_without_seams() {
        let sb = Sandbox::new(Some(&broker(8, 4)));
        sb.presence(
            "away",
            json!({ "source": "seam", "seams": { "BLUT_LOGINCTL": "/fake/loginctl" } }),
        );
        let snap = blut::queue::snapshot_with(blut::queue::SnapshotOptions::new()).unwrap();
        let view = snap.presence.expect("[presence] is configured");
        assert_eq!(view.state.as_str(), "unknown");
        assert_eq!(
            (view.source.as_str(), view.profile.as_str()),
            ("seam", "present")
        );
        // Unknown admits with the present profile, though the file says away.
        let ledger = sb.ledger();
        let q = query("batch-a", "gpu=2", QueueClass::Batch);
        assert_eq!(rules(&held(&ledger, &q)), ["presence.gpu"]);
        // The same record written live is believed.
        sb.presence("away", json!({}));
        drop(admit(&ledger, &q));
    }

    // ── Overrides ───────────────────────────────────────────────────────

    fn blut(args: &[&str]) -> anyhow::Result<()> {
        let mut argv = vec!["blut".to_string()];
        argv.extend(args.iter().map(|a| a.to_string()));
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(blut::cli::run_from(
                blut::framework::cookbook::Catalog::new(),
                argv,
            ))
    }

    fn snapshot_presence() -> blut_types::sched::PresenceView {
        blut::queue::snapshot_with(blut::queue::SnapshotOptions::new())
            .unwrap()
            .presence
            .expect("[presence] is configured")
    }

    #[test]
    fn overrides_end_and_bad_ones_are_ignored() {
        let sb = Sandbox::new(Some(&broker(8, 0)));
        // `set` needs --for, and at most 24h of it.
        let err = blut(&["host", "presence", "set", "away"]).expect_err("no --for");
        assert_eq!(blut::cli::exit_code_of(&err), 2, "{err:#}");
        assert!(format!("{err:#}").contains("--for"), "{err:#}");
        let err = blut(&["host", "presence", "set", "away", "--for", "25h"]).expect_err("25h");
        assert_eq!(blut::cli::exit_code_of(&err), 2, "{err:#}");
        assert!(format!("{err:#}").contains("at most 24h"), "{err:#}");
        assert!(!sb.admission().join("presence_override.json").exists());

        sb.presence("present", json!({}));
        blut(&[
            "host", "presence", "set", "away", "--for", "1h", "--reason", "lunch",
        ])
        .unwrap();
        let ov: Value = serde_json::from_slice(
            &std::fs::read(sb.admission().join("presence_override.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(ov["state"], "away");
        assert_eq!(ov["source"], "override");
        assert_eq!(ov["reason"], "lunch");
        let until = ov["until_unix_ms"].as_u64().unwrap();
        assert!(until > now_ms() + 3_500_000 && until <= now_ms() + 3_600_000);
        let view = snapshot_presence();
        assert_eq!(
            (view.state.as_str(), view.source.as_str()),
            ("away", "override")
        );
        assert_eq!(view.override_until_unix_ms, Some(until));
        // The envelope follows the override: away caps nothing.
        let ledger = sb.ledger();
        drop(admit(
            &ledger,
            &query("batch-a", "cpu=3", QueueClass::Batch),
        ));

        // An expired override is ignored.
        let mut expired = ov.clone();
        expired["until_unix_ms"] = json!(now_ms() - 1);
        std::fs::write(
            sb.admission().join("presence_override.json"),
            expired.to_string(),
        )
        .unwrap();
        assert_eq!(snapshot_presence().state.as_str(), "present");
        // So is an unreadable one, and one without until_unix_ms.
        for body in ["{\"state\": \"away\"".to_string(), {
            let mut v = ov.clone();
            v.as_object_mut().unwrap().remove("until_unix_ms");
            v.to_string()
        }] {
            std::fs::write(sb.admission().join("presence_override.json"), body).unwrap();
            assert_eq!(snapshot_presence().state.as_str(), "present");
        }
        blut(&["host", "presence", "clear"]).unwrap();
        assert!(!sb.admission().join("presence_override.json").exists());
        blut(&["host", "presence", "clear"]).expect("clearing nothing is fine");
    }

    #[test]
    fn set_refuses_without_presence_configured() {
        let sb = Sandbox::new(Some(
            "[queue]\ncapacity = { cpu = 4, ram = \"8G\", gpu = 0 }\n",
        ));
        let err = blut(&["host", "presence", "set", "present", "--for", "10m"]).unwrap_err();
        assert!(format!("{err:#}").contains("presence is off"), "{err:#}");
        assert!(!sb.admission().join("presence_override.json").exists());
    }

    // ── The CLI ─────────────────────────────────────────────────────────

    /// The child: run the CLI with the arguments in `CLI_ENV` between two
    /// markers, so the parent can cut its output out of the harness's.
    #[test]
    #[ignore = "child-process entry for the CLI output cases"]
    fn cli_child() {
        let Ok(args) = std::env::var(CLI_ENV) else {
            return;
        };
        let args: Vec<String> = serde_json::from_str(&args).unwrap();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        use std::io::Write;
        println!("<<<cli");
        std::io::stdout().flush().unwrap();
        let result = rt.block_on(blut::cli::run_from(
            blut::framework::cookbook::Catalog::new(),
            args,
        ));
        std::io::stdout().flush().unwrap();
        println!("cli>>>");
        std::io::stdout().flush().unwrap();
        if let Err(e) = result {
            eprintln!("child error: {e:#}");
            std::process::exit(1);
        }
    }

    /// What `blut <args>` printed, run in a child with this environment.
    fn cli_output(sb: &Sandbox, args: &[&str]) -> String {
        let argv: Vec<String> = std::iter::once("blut")
            .chain(args.iter().copied())
            .map(String::from)
            .collect();
        let out = Command::new(std::env::current_exe().unwrap())
            .args([
                "host::cli_child",
                "--exact",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CLI_ENV, serde_json::to_string(&argv).unwrap())
            .current_dir(sb.path())
            .stdin(Stdio::null())
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        assert!(
            out.status.success(),
            "blut {args:?} failed:\n{stdout}\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let start = stdout.find("<<<cli\n").expect("start marker") + "<<<cli\n".len();
        let end = stdout.find("cli>>>").expect("end marker");
        stdout[start..end].to_string()
    }

    fn cli_json(sb: &Sandbox, args: &[&str]) -> Value {
        let out = cli_output(sb, args);
        serde_json::from_str(&out).unwrap_or_else(|e| panic!("{args:?}: {e}\n{out}"))
    }

    fn fixture(name: &str) -> String {
        format!(
            "{}/tests/fixtures/presence/{name}.json",
            env!("CARGO_MANIFEST_DIR")
        )
    }

    #[test]
    fn show_reads_each_fixture_and_its_explain_json_replays_as_readings() {
        let sb = Sandbox::new(Some(&broker(8, 0)));
        for (name, state) in [
            ("present", "present"),
            ("away-locked", "away"),
            ("away-idle", "away"),
            ("locked-ssh", "present"),
            ("locked-idle-ssh", "away"),
            ("no-session", "unknown"),
            ("error", "unknown"),
        ] {
            let file = fixture(name);
            let out = cli_json(
                &sb,
                &[
                    "host",
                    "presence",
                    "show",
                    "--explain",
                    "--json",
                    "--readings",
                    &file,
                ],
            );
            assert_eq!(out["next"]["state"], state, "{name}: {out:#}");
            assert_eq!(
                out["state"], "unknown",
                "{name}: no tick wrote presence.json"
            );
            assert_eq!(out["profile"], "present");
            assert!(out["readings"].is_object(), "{name}: {out:#}");
            // The whole output replays, and so does its readings object.
            let whole = sb.path().join(format!("{name}.out.json"));
            std::fs::write(&whole, out.to_string()).unwrap();
            let readings = sb.path().join(format!("{name}.readings.json"));
            std::fs::write(&readings, out["readings"].to_string()).unwrap();
            for replay in [&whole, &readings] {
                let again = cli_json(
                    &sb,
                    &[
                        "host",
                        "presence",
                        "show",
                        "--explain",
                        "--json",
                        "--readings",
                        replay.to_str().unwrap(),
                    ],
                );
                assert_eq!(again["next"], out["next"], "{name}");
                assert_eq!(again["readings"], out["readings"], "{name}");
            }
        }
        assert!(
            !sb.admission().join("presence.json").exists(),
            "show writes nothing"
        );
        let text = cli_output(
            &sb,
            &[
                "host",
                "presence",
                "show",
                "--readings",
                &fixture("away-locked"),
            ],
        );
        assert!(text.contains("next tick  away: locked for 75s"), "{text}");
    }

    #[test]
    fn show_and_set_without_presence_configured() {
        let sb = Sandbox::new(Some(
            "[queue]\ncapacity = { cpu = 4, ram = \"8G\", gpu = 0 }\n",
        ));
        let out = cli_json(&sb, &["host", "presence", "show", "--json"]);
        assert_eq!(
            out,
            json!({ "schema": "blut.presence-show/v1", "configured": false })
        );
        let text = cli_output(&sb, &["host", "presence", "show"]);
        assert!(text.starts_with("presence is off"), "{text}");
    }

    #[test]
    fn queue_status_json_carries_presence_only_when_configured() {
        let sb = Sandbox::new(Some(
            "[queue]\ncapacity = { cpu = 4, ram = \"8G\", gpu = 0 }\n",
        ));
        let off = cli_json(&sb, &["queue", "status", "--json"]);
        assert!(off.get("presence").is_none(), "{off:#}");
        drop(sb);
        let sb = Sandbox::new(Some(&broker(8, 0)));
        sb.presence("away", json!({ "frozen": 1 }));
        let on = cli_json(&sb, &["queue", "status", "--json"]);
        let presence = &on["presence"];
        assert_eq!(presence["state"], "away", "{on:#}");
        assert_eq!(presence["profile"], "away");
        assert_eq!(presence["source"], "live");
        assert_eq!(presence["frozen"], 1);
    }

    #[test]
    fn reading_presence_creates_nothing_and_never_runs_loginctl() {
        let mut sb = Sandbox::new(Some(&broker(8, 0)));
        let bin = sb.path().join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        let log = sb.path().join("loginctl.log");
        let stub = bin.join("loginctl");
        std::fs::write(
            &stub,
            format!("#!/bin/sh\necho \"$@\" >> '{}'\nexit 0\n", log.display()),
        )
        .unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).unwrap();
        let path = format!(
            "{}:{}",
            bin.display(),
            std::env::var("PATH").unwrap_or_default()
        );
        sb.set("PATH", &path);
        let before = sb.tree();
        assert!(
            std::fs::read_dir(sb.admission()).unwrap().next().is_none(),
            "an empty admission dir"
        );
        let snap = blut::queue::snapshot_with(blut::queue::SnapshotOptions::new()).unwrap();
        assert_eq!(snap.presence.unwrap().state.as_str(), "unknown");
        let status = cli_json(&sb, &["queue", "status", "--json"]);
        assert_eq!(status["presence"]["state"], "unknown");
        assert_eq!(sb.tree(), before, "nothing was created");
        assert!(
            !log.exists(),
            "loginctl ran: {:?}",
            std::fs::read_to_string(&log)
        );
        // The stub works: running it directly does log.
        let ran = Command::new("loginctl")
            .env("PATH", &path)
            .status()
            .unwrap();
        assert!(ran.success() && log.exists());
    }
}
