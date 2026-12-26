// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The W&B and Trackio sinks against fake `wandb` and `trackio` modules
//! (tests/fixtures/fake_*): the bridge protocol, the deterministic W&B id,
//! `step = seq`, a crashed bridge restarting from what it logged, error
//! replies that never echo a request, credentials only in the child's
//! environment, and custody for the off-box modes. Needs `python3`; no
//! tracker, no network.
#![cfg(unix)]

mod support;

use std::io::{BufRead as _, BufReader, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use blut_track::TrackConfig;
use blut_track::sinks::bridge::BRIDGE_PY;
use serde_json::{Value, json};
use support::Fixture;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn pythonpath() -> String {
    format!(
        "{}:{}",
        fixtures().join("fake_wandb").display(),
        fixtures().join("fake_trackio").display()
    )
}

/// A `python` for sink `name`: python3 with the fakes on its path, recording
/// to `<dir>/<name>.jsonl`, with `extra` in its environment.
fn python(fx: &Fixture, name: &str, extra: &[(&str, String)]) -> PathBuf {
    let path = fx.dir.path().join(format!("python-{name}"));
    let mut script = format!(
        "#!/bin/sh\nexport PYTHONPATH='{}'\nexport FAKE_TRACKER_LOG='{}'\n",
        pythonpath(),
        log_of(fx, name).display()
    );
    for (k, v) in extra {
        script.push_str(&format!("export {k}='{v}'\n"));
    }
    script.push_str("exec python3 \"$@\"\n");
    std::fs::write(&path, script).unwrap();
    use std::os::unix::fs::PermissionsExt as _;
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path
}

fn log_of(fx: &Fixture, name: &str) -> PathBuf {
    fx.dir.path().join(format!("{name}.jsonl"))
}

fn events(fx: &Fixture, name: &str) -> Vec<Value> {
    std::fs::read_to_string(log_of(fx, name))
        .unwrap_or_default()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn calls<'a>(events: &'a [Value], call: &str) -> Vec<&'a Value> {
    events.iter().filter(|e| e["call"] == call).collect()
}

fn steps(events: &[Value]) -> Vec<u64> {
    calls(events, "log")
        .iter()
        .map(|e| e["step"].as_u64().unwrap())
        .collect()
}

/// `[track]` with the fixture's stub `blut`, `sinks` as TOML, and one route to
/// every sink named in `route`.
fn config_text(fx: &Fixture, sinks: &str, route: &[&str]) -> String {
    format!(
        "[track]\nblut = {:?}\n{sinks}\n[[track.route]]\nname = \"all\"\nsinks = {route:?}\n",
        fx.blut.display().to_string()
    )
}

fn config(fx: &Fixture, sinks: &str, route: &[&str]) -> TrackConfig {
    TrackConfig::parse(&config_text(fx, sinks, route)).unwrap()
}

fn wandb_sink(name: &str, python: &Path, more: &str) -> String {
    format!(
        "\n[[track.sink]]\nname = {name:?}\nkind = \"wandb\"\npython = {:?}\n{more}",
        python.display().to_string()
    )
}

fn trackio_sink(name: &str, python: &Path, more: &str) -> String {
    format!(
        "\n[[track.sink]]\nname = {name:?}\nkind = \"trackio\"\npython = {:?}\n{more}",
        python.display().to_string()
    )
}

/// Metric line `seq` at `step` and `epoch`.
fn point(fx: &Fixture, job: &str, seq: u64, step: i64, epoch: i64, loss: f64) {
    fx.append(
        &fx.metrics_path(job),
        &json!({
            "kind": "metric", "v": 1, "seq": seq, "at_ms": 1_000 + seq, "node_idx": 0,
            "stage": "train", "step": step, "epoch": epoch, "source": "metric",
            "values": {"loss": loss}, "restricted": false,
        }),
    );
}

// ── the protocol ─────────────────────────────────────────────────────

#[test]
fn the_bridge_speaks_json_lines_and_its_errors_never_echo_a_request() {
    let fx = Fixture::new();
    let floor = fx.dir.path().join("floor");
    let mut child = Command::new("python3")
        .args(["-u", "-c", BRIDGE_PY])
        .current_dir(fx.dir.path())
        .env("PYTHONPATH", pythonpath())
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("FAKE_TRACKER_LOG", log_of(&fx, "raw"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    let mut ask = |line: String| -> Value {
        writeln!(stdin, "{line}").unwrap();
        let mut reply = String::new();
        stdout.read_line(&mut reply).unwrap();
        serde_json::from_str(&reply).unwrap_or_else(|e| panic!("{e}: {reply:?}"))
    };
    const SECRET: &str = "SECRET-PAYLOAD-7f3a";

    let r = ask(json!({"id": 1, "op": "open"}).to_string());
    assert_eq!(
        r,
        json!({"id": 1, "ok": false, "error": "hello must come first"})
    );

    let r = ask(format!("not json {SECRET}"));
    assert_eq!(r, json!({"id": null, "ok": false, "error": "bad request"}));

    let r = ask(
        json!({"id": 2, "op": "hello", "kind": "wandb", "floor_dir": floor,
               "settings": {"project": "p", "dir": fx.dir.path()}})
        .to_string(),
    );
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["library"], "0.0-fake");

    let r = ask(json!({"id": 3, "op": SECRET}).to_string());
    assert_eq!(r, json!({"id": 3, "ok": false, "error": "unknown op"}));

    let r = ask(json!({"id": 4, "op": "open", "request": {
        "root_run_uid": "J1", "run_name": "J1", "project": null,
        "tags": [["blut.experiment", "lr"], ["blut.arm", "warmup"], ["blut.tag.fast", "true"]],
    }})
    .to_string());
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["external_id"], "blut-J1");
    assert_eq!(r["container_id"], "p");
    assert_eq!(r["created"], true);
    assert_eq!(r["floor"], json!({"seq": null, "steps": {}, "params": []}));

    // The fake raises with the data in its message: the reply names the
    // class only.
    let r = ask(
        json!({"id": 5, "op": "send", "external_id": "blut-J1", "params": [], "tags": [],
        "metrics": [
            {"key": "explode", "value": 1.0, "step": 1, "seq": 1},
            {"key": SECRET, "value": 2.0, "step": 1, "seq": 1},
        ]})
        .to_string(),
    );
    assert_eq!(
        r,
        json!({"id": 5, "ok": false, "error": "wandb.log failed: ValueError"})
    );

    let r = ask(
        json!({"id": 6, "op": "open", "request": {"root_run_uid": format!("../{SECRET}")}})
            .to_string(),
    );
    assert_eq!(r["ok"], false);
    assert!(!r.to_string().contains(SECRET), "{r}");

    let r = ask(
        json!({"id": 7, "op": "send", "external_id": "blut-J1", "params": [], "tags": [["blut.seq", "2"]],
               "metrics": [{"key": "train/loss", "value": 0.5, "step": 10, "seq": 2, "epoch": 1}]})
        .to_string(),
    );
    assert_eq!(r, json!({"id": 7, "ok": true}));
    let r = ask(json!({"id": 8, "op": "floor", "external_id": "blut-J1"}).to_string());
    assert_eq!(
        r["floor"],
        json!({"seq": 2, "steps": {"train/loss": 10}, "params": []})
    );
    let r = ask(json!({"id": 9, "op": "floor", "external_id": SECRET}).to_string());
    assert_eq!(r, json!({"id": 9, "ok": false, "error": "unknown run"}));

    drop(stdin);
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    // What the library printed went to stderr, not into the protocol.
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("fake run starting"), "{stderr}");
    // End of input flushed the open run.
    let ev = events(&fx, "raw");
    assert_eq!(calls(&ev, "finish").len(), 1);
    assert_eq!(steps(&ev), [2]);
}

// ── W&B ──────────────────────────────────────────────────────────────

#[test]
fn wandb_uses_the_job_id_and_logs_each_line_at_its_seq() {
    let fx = Fixture::new();
    let py = python(&fx, "wb", &[]);
    let mut poller = fx.poller(config(&fx, &wandb_sink("wb", &py, ""), &["wb"]));
    fx.ledger(&fx.started("J1", "research", json!({"tags": ["fast"]})));
    fx.params("J1", json!({"lr": 0.01}));
    for seq in 1..=5 {
        point(&fx, "J1", seq, 10 * seq as i64, 1, 1.0 / seq as f64);
    }
    let report = fx.poll(&mut poller);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(report.points, 5);
    fx.ledger(&fx.ended("J1", "completed"));
    let report = fx.poll(&mut poller);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(report.closed, 1);
    drop(poller);

    let ev = events(&fx, "wb");
    let init = calls(&ev, "init");
    assert_eq!(init.len(), 1, "{ev:?}");
    let kw = &init[0]["kwargs"];
    assert_eq!(kw["id"], "blut-J1");
    assert_eq!(kw["name"], "J1");
    assert_eq!(kw["project"], "blut");
    assert_eq!(kw["group"], "lr");
    assert_eq!(kw["job_type"], "warmup");
    assert_eq!(kw["tags"], json!(["fast"]));
    assert_eq!(kw["mode"], "offline");
    assert_eq!(kw["resume"], "allow");
    assert_eq!(kw["config"]["blut.run_uid"], "J1");
    assert_eq!(
        kw["dir"].as_str().unwrap(),
        fx.state.join("bridge/wb").display().to_string()
    );
    assert_eq!(init[0]["env_mode"], "offline");
    assert_eq!(steps(&ev), [1, 2, 3, 4, 5], "step = seq");
    let first = calls(&ev, "log")[0];
    assert_eq!(
        first["data"],
        json!({"train/loss": 1.0, "blut/step": 10, "blut/epoch": 1})
    );
    assert!(
        calls(&ev, "config")
            .iter()
            .any(|e| e["values"]["lr"] == "0.01"),
        "{ev:?}"
    );
    let summary = calls(&ev, "summary");
    assert_eq!(summary.last().unwrap()["key"], "blut/outcome");
    assert_eq!(summary.last().unwrap()["value"], "finished");
    let finish = calls(&ev, "finish");
    assert_eq!(finish.len(), 1);
    assert_eq!(finish[0]["exit_code"], 0);
    assert!(calls(&ev, "cli").is_empty(), "no sync without on-finish");
    let links = fx.links();
    assert_eq!(links.len(), 1);
    assert!(
        links[0].contains("--sink wb --sink-kind wandb --external-id blut-J1"),
        "{links:?}"
    );
}

#[test]
fn a_crashed_bridge_restarts_and_resumes_without_duplicates() {
    let fx = Fixture::new();
    let counter = fx.dir.path().join("crash-counter");
    let py = python(
        &fx,
        "wb",
        &[
            ("FAKE_CRASH_LOG_AT", "3".into()),
            ("FAKE_CRASH_COUNTER", counter.display().to_string()),
        ],
    );
    let mut poller = fx.poller(config(&fx, &wandb_sink("wb", &py, ""), &["wb"]));
    fx.ledger(&fx.started("J1", "research", json!({})));
    for seq in 1..=6 {
        point(&fx, "J1", seq, seq as i64, 0, seq as f64);
    }
    // The child dies at its third log call, in the middle of a send; the sink
    // starts a new one and sends again.
    let report = fx.poll(&mut poller);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    let ev = events(&fx, "wb");
    let pids: std::collections::BTreeSet<_> = calls(&ev, "init")
        .iter()
        .map(|e| e["pid"].as_u64().unwrap())
        .collect();
    assert_eq!(pids.len(), 2, "a second child: {ev:?}");
    assert!(
        calls(&ev, "init")
            .iter()
            .all(|e| e["kwargs"]["id"] == "blut-J1")
    );
    assert_eq!(steps(&ev), [1, 2, 3, 4, 5, 6], "none twice, none lost");

    // A new sidecar (the old one gone) continues from the bridge's record.
    drop(poller);
    for seq in 7..=8 {
        point(&fx, "J1", seq, seq as i64, 0, seq as f64);
    }
    let mut poller = fx.poller(config(&fx, &wandb_sink("wb", &py, ""), &["wb"]));
    let report = fx.poll(&mut poller);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(steps(&events(&fx, "wb")), [1, 2, 3, 4, 5, 6, 7, 8]);

    // A lost state: the run is opened again by its id and nothing is resent.
    drop(poller);
    std::fs::remove_file(fx.state.join("track-state.json")).unwrap();
    let mut poller = fx.poller(config(&fx, &wandb_sink("wb", &py, ""), &["wb"]));
    let report = fx.poll(&mut poller);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(report.points, 0);
    assert_eq!(steps(&events(&fx, "wb")), [1, 2, 3, 4, 5, 6, 7, 8]);
}

#[test]
fn a_resumed_attempt_continues_the_same_wandb_run() {
    let fx = Fixture::new();
    let py = python(&fx, "wb", &[]);
    let sink = wandb_sink("wb", &py, "sync = \"on-finish\"\n");
    let mut poller = fx.poller(config(&fx, &sink, &["wb"]));
    // Another run's folder, whose id starts with this one's: never synced.
    // An off-box sink keeps its folders apart from what it held while local.
    std::fs::create_dir_all(
        fx.state
            .join("bridge/wb/off-box/wandb/offline-run-20260101_000000-blut-J10"),
    )
    .unwrap();
    fx.ledger(&fx.started("J1", "research", json!({})));
    point(&fx, "J1", 1, 1, 0, 1.0);
    fx.ledger(&fx.ended("J1", "failed"));
    assert!(fx.poll(&mut poller).errors.is_empty());
    fx.ledger(&fx.resumed("J1", 2));
    point(&fx, "J1", 2, 2, 0, 0.5);
    fx.ledger(&fx.ended("J1~a2", "completed"));
    let report = fx.poll(&mut poller);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    let ev = events(&fx, "wb");
    let ids: Vec<_> = calls(&ev, "init")
        .iter()
        .map(|e| e["kwargs"]["id"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(ids, ["blut-J1", "blut-J1"]);
    let codes: Vec<_> = calls(&ev, "finish")
        .iter()
        .map(|e| e["exit_code"].clone())
        .collect();
    assert_eq!(codes, [json!(1), json!(0)]);
    assert_eq!(steps(&ev), [1, 2]);
    // Each close syncs every offline folder of the run, and only those.
    let synced: Vec<Vec<String>> = calls(&ev, "cli")
        .iter()
        .map(|e| {
            e["argv"].as_array().unwrap()[1..]
                .iter()
                .map(|p| p.as_str().unwrap().rsplit('/').next().unwrap().to_string())
                .collect()
        })
        .collect();
    assert_eq!(
        synced,
        [
            vec!["offline-run-20261214_000001-blut-J1".to_string()],
            vec![
                "offline-run-20261214_000001-blut-J1".to_string(),
                "offline-run-20261214_000002-blut-J1".to_string(),
            ],
        ]
    );
}

/// EMIT-S3: every W&B run is opened with settings that keep what wandb
/// gathers of this machine out of the folder a sync uploads (wandb 0.31.3's
/// names). A wandb that will not take them opens no off-box run; a local
/// one opens with its defaults.
#[test]
fn wandb_runs_carry_nothing_of_the_machine() {
    let expected = json!({
        "x_disable_meta": true,
        "x_disable_stats": true,
        "x_disable_machine_info": true,
        "console": "off",
        "disable_git": true,
        "disable_code": true,
        "save_code": false,
        "x_save_requirements": false,
        "disable_job_creation": true,
        "host": "blut-track",
    });
    for (more, off_box) in [("", false), ("sync = \"on-finish\"\n", true)] {
        let fx = Fixture::new();
        let py = python(&fx, "wb", &[]);
        let mut poller = fx.poller(config(&fx, &wandb_sink("wb", &py, more), &["wb"]));
        fx.ledger(&fx.started("J1", "research", json!({})));
        point(&fx, "J1", 1, 1, 0, 1.0);
        fx.ledger(&fx.ended("J1", "completed"));
        let report = fx.poll(&mut poller);
        assert!(report.errors.is_empty(), "{off_box}: {:?}", report.errors);
        drop(poller);
        let ev = events(&fx, "wb");
        let init = calls(&ev, "init");
        assert_eq!(init.len(), 1, "{off_box}: {ev:?}");
        assert_eq!(init[0]["kwargs"]["settings"], expected, "{off_box}");
        let env: Vec<&str> = init[0]["env_names"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        for name in ["WANDB_DISABLE_GIT", "WANDB_DISABLE_CODE"] {
            assert!(env.contains(&name), "{off_box}: {name} in {env:?}");
        }
    }
    for (more, off_box) in [("", false), ("sync = \"on-finish\"\n", true)] {
        let fx = Fixture::new();
        let py = python(&fx, "wb", &[("FAKE_WANDB_SETTINGS", "refuse".into())]);
        let mut poller = fx.poller(config(&fx, &wandb_sink("wb", &py, more), &["wb"]));
        fx.ledger(&fx.started("J1", "research", json!({})));
        point(&fx, "J1", 1, 1, 0, 1.0);
        let report = fx.poll(&mut poller);
        drop(poller);
        let ev = events(&fx, "wb");
        let init = calls(&ev, "init");
        if off_box {
            assert!(init.is_empty(), "{ev:?}");
            assert!(calls(&ev, "log").is_empty(), "{ev:?}");
            assert!(
                report
                    .errors
                    .iter()
                    .any(|e| e.contains("does not take the settings")),
                "{:?}",
                report.errors
            );
        } else {
            assert!(report.errors.is_empty(), "{:?}", report.errors);
            assert_eq!(init.len(), 1, "{ev:?}");
            assert_eq!(init[0]["kwargs"].get("settings"), None);
        }
    }
}

// ── Trackio ──────────────────────────────────────────────────────────

#[test]
fn trackio_opens_by_name_and_logs_at_seq() {
    let fx = Fixture::new();
    let py = python(&fx, "tio", &[]);
    let dir = fx.dir.path().join("trackio-data");
    let sink = trackio_sink(
        "tio",
        &py,
        &format!("dir = {:?}\n", dir.display().to_string()),
    );
    let mut poller = fx.poller(config(&fx, &sink, &["tio"]));
    fx.ledger(&fx.started("J1", "research", json!({})));
    fx.params("J1", json!({"lr": 0.01}));
    for seq in 1..=3 {
        point(&fx, "J1", seq, seq as i64 * 100, 0, seq as f64);
    }
    fx.ledger(&fx.ended("J1", "completed"));
    let report = fx.poll(&mut poller);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(report.closed, 1);
    let ev = events(&fx, "tio");
    let init = calls(&ev, "init");
    assert_eq!(init.len(), 1, "{ev:?}");
    assert_eq!(init[0]["project"], "blut");
    assert_eq!(init[0]["name"], "J1");
    assert_eq!(init[0]["group"], "lr");
    assert_eq!(init[0]["resume"], "allow");
    assert_eq!(init[0]["config"]["lr"], "0.01");
    assert_eq!(init[0]["env_dir"], dir.display().to_string());
    assert_eq!(init[0]["space_id"], Value::Null);
    // EMIT-S4: Trackio gathers nothing of the machine and serves nothing.
    for (arg, value) in [
        ("auto_log_gpu", false),
        ("auto_log_cpu", false),
        ("capture_console", false),
        ("embed", false),
    ] {
        assert_eq!(init[0][arg], value, "{arg}");
    }
    assert_eq!(steps(&ev), [1, 2, 3]);
    assert_eq!(calls(&ev, "log")[2]["data"]["blut/step"], 300);
    assert_eq!(calls(&ev, "finish").len(), 1);
    let links = fx.links();
    assert!(
        links[0].contains("--sink-kind trackio --external-id J1"),
        "{links:?}"
    );
}

// ── custody ──────────────────────────────────────────────────────────

#[test]
fn clinical_runs_never_reach_wandb_sync_or_trackio_spaces_or_servers() {
    let fx = Fixture::new();
    let names = ["wb-sync", "tio-space", "tio-server", "wb-local"];
    let py: Vec<_> = names.iter().map(|n| python(&fx, n, &[])).collect();
    let sinks = [
        wandb_sink(names[0], &py[0], "sync = \"on-finish\"\n"),
        trackio_sink(names[1], &py[1], "space_id = \"someone/space\"\n"),
        trackio_sink(names[2], &py[2], "server_url = \"http://127.0.0.1:7860\"\n"),
        wandb_sink(names[3], &py[3], ""),
    ]
    .concat();
    let mut poller = fx.poller(config(&fx, &sinks, &names));
    for (job, tenant) in [("J-clin", "clinical/prod"), ("J-ok", "research")] {
        fx.ledger(&fx.started(job, tenant, json!({})));
        point(&fx, job, 1, 1, 0, 1.0);
        fx.ledger(&fx.ended(job, "completed"));
    }
    let report = fx.poll(&mut poller);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(report.refused, 3, "three off-box sinks, one clinical run");

    let opened = |name: &str| -> Vec<String> {
        calls(&events(&fx, name), "init")
            .iter()
            .map(|e| {
                e["kwargs"]["id"]
                    .as_str()
                    .or(e["name"].as_str())
                    .unwrap()
                    .to_string()
            })
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect()
    };
    assert_eq!(opened("wb-sync"), ["blut-J-ok"]);
    assert_eq!(opened("tio-space"), ["J-ok"]);
    assert_eq!(opened("tio-server"), ["J-ok"]);
    assert_eq!(opened("wb-local"), ["blut-J-clin", "blut-J-ok"]);
    let space = calls(&events(&fx, "tio-space"), "init")[0].clone();
    assert_eq!(space["space_id"], "someone/space");

    // `on-finish` syncs the finished run's offline folder.
    let cli = calls(&events(&fx, "wb-sync"), "cli")
        .into_iter()
        .cloned()
        .collect::<Vec<_>>();
    assert_eq!(cli.len(), 1);
    assert_eq!(cli[0]["argv"].as_array().unwrap().len(), 2, "{cli:?}");
    assert_eq!(cli[0]["argv"][0], "sync");
    assert!(
        cli[0]["argv"][1].as_str().unwrap().ends_with("-blut-J-ok"),
        "{cli:?}"
    );
    // No link to an off-box sink for the clinical run.
    for link in fx.links() {
        if link.contains("--root-run-uid J-clin ") {
            assert!(link.contains("--sink wb-local "), "{link}");
        }
    }
}

/// R1.5: a sink that was local and is now off-box (`sync = "on-finish"`
/// added, a Trackio `server_url` set) kept what its bridge held while
/// local: `wandb sync` uploaded every offline folder of the run, the
/// local-era one with its unfiltered config among them, and Trackio's
/// held config went into the off-box `init`. An off-box sink mirrors the
/// run afresh, through the off-box filters, and uploads only what it wrote.
#[test]
fn a_sink_that_moves_off_the_box_sends_nothing_it_held_while_local() {
    const RAW: &str = "/srv/ward7/rec.edf";
    let fx = Fixture::new();
    let names = ["wb-local", "wb-off", "tio-local", "tio-off"];
    let py: Vec<_> = names.iter().map(|n| python(&fx, n, &[])).collect();
    let wandb_dir = fx.dir.path().join("wandb-dir");
    let dir = format!("dir = {:?}\n", wandb_dir.display().to_string());
    let era = |wb: &Path, wb_more: &str, tio: &Path, tio_more: &str| {
        [
            wandb_sink("wb", wb, &format!("{dir}{wb_more}")),
            trackio_sink("tio", tio, tio_more),
        ]
        .concat()
    };

    // While local: params unfiltered; Trackio holds them until a value.
    let mut poller = fx.poller(config(&fx, &era(&py[0], "", &py[2], ""), &["wb", "tio"]));
    fx.ledger(&fx.started("J1", "research", json!({})));
    fx.params("J1", json!({"data": RAW, "lr": 0.1}));
    point(&fx, "J1", 1, 1, 0, 1.0);
    fx.ledger(&fx.ended("J1", "failed"));
    let report = fx.poll(&mut poller);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert!(
        std::fs::read_to_string(log_of(&fx, "wb-local"))
            .unwrap()
            .contains(RAW),
        "a local sink is sent the params as they are"
    );

    // Off-box now, under the same names; the run resumes.
    let mut poller = fx.poller(config(
        &fx,
        &era(
            &py[1],
            "sync = \"on-finish\"\n",
            &py[3],
            "server_url = \"http://127.0.0.1:7860\"\n",
        ),
        &["wb", "tio"],
    ));
    fx.ledger(&fx.resumed("J1", 2));
    point(&fx, "J1", 2, 2, 0, 0.5);
    fx.ledger(&fx.ended("J1~a2", "completed"));
    let report = fx.poll(&mut poller);
    assert!(report.errors.is_empty(), "{:?}", report.errors);

    for name in ["wb-off", "tio-off"] {
        let text = std::fs::read_to_string(log_of(&fx, name)).unwrap();
        assert!(!text.contains(RAW), "{name}: {text}");
        assert!(
            !calls(&events(&fx, name), "init").is_empty(),
            "{name} opened the run"
        );
    }
    let off = events(&fx, "wb-off");
    let synced: Vec<String> = calls(&off, "cli")
        .iter()
        .flat_map(|e| e["argv"].as_array().unwrap()[1..].to_vec())
        .map(|p| p.as_str().unwrap().rsplit('/').next().unwrap().to_string())
        .collect();
    // The local era wrote the first folder; only the off-box one leaves.
    assert_eq!(synced, ["offline-run-20261214_000001-blut-J1"]);
    let off_init = calls(&events(&fx, "tio-off"), "init")[0].clone();
    assert_eq!(off_init["config"]["lr"], "0.1", "{off_init}");
}

// ── credentials ──────────────────────────────────────────────────────

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            walk(&path, out);
        } else {
            out.push(path);
        }
    }
}

#[test]
fn credentials_reach_the_child_only_through_its_environment() {
    const WANDB_KEY: &str = "wandb-key-0c1d2e3f4a5b";
    const WRITE_TOKEN: &str = "write-token-9a8b7c6d";
    let fx = Fixture::new();
    let wb = python(&fx, "wb", &[]);
    let tio = python(&fx, "tio", &[]);
    let sinks = [
        wandb_sink("wb", &wb, "api_key = { name = \"BLUT_TEST_WANDB_KEY\" }\n"),
        trackio_sink(
            "tio",
            &tio,
            "server_url = \"http://192.0.2.1:9\"\nwrite_token = { name = \"BLUT_TEST_WRITE_TOKEN\" }\n",
        ),
    ]
    .concat();
    let config = fx.dir.path().join("track.toml");
    std::fs::write(&config, config_text(&fx, &sinks, &["wb", "tio"])).unwrap();
    fx.ledger(&fx.started("J1", "research", json!({})));
    point(&fx, "J1", 1, 1, 0, 1.0);
    fx.ledger(&fx.ended("J1", "completed"));
    let home = fx.dir.path().join("home");
    let out = Command::new(env!("CARGO_BIN_EXE_blut-track"))
        .args(["sync", "--config"])
        .arg(&config)
        .env("HOME", &home)
        .env(
            "XDG_STATE_HOME",
            fx.state.parent().unwrap().join("xdg-state"),
        )
        .env("XDG_CONFIG_HOME", home.join(".config"))
        .env("LAMU_TRAIN_DATA_DIR", &fx.data)
        .env("LAMU_TRAIN_JOBS_DIR", &fx.jobs)
        .env("BLUT_TEST_WANDB_KEY", WANDB_KEY)
        .env("BLUT_TEST_WRITE_TOKEN", WRITE_TOKEN)
        // Would send a local sink off-box; the child never gets them.
        .env("TRACKIO_SPACE_ID", "leak/space")
        .env("TRACKIO_SERVER_URL", "http://198.51.100.1")
        .env("WANDB_MODE", "online")
        // Would steer a library; the child never gets them either (EMIT-S4).
        .env("GRADIO_SHARE", "True")
        .env("GRADIO_SERVER_NAME", "0.0.0.0")
        .env("TRACKIO_WRITE_TOKEN", "inherited-token")
        .env("TRACKIO_WEBHOOK_URL", "https://hook.example")
        .env("TRACKIO_BUCKET_ID", "leak/bucket")
        .env("SYSTEM", "spaces")
        .env("HF_TOKEN", "inherited-hf")
        .env("WANDB__DISABLE_STATS", "false")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stdout}\n{stderr}");

    let wb_init = calls(&events(&fx, "wb"), "init")[0].clone();
    let reversed = |s: &str| s.chars().rev().collect::<String>();
    assert_eq!(wb_init["api_key_reversed"], reversed(WANDB_KEY));
    assert_eq!(wb_init["env_mode"], "offline");
    assert_eq!(wb_init["argv"], json!(["-c"]));
    let cmdline = wb_init["cmdline"].as_array().unwrap();
    assert_eq!(cmdline[1..3], [json!("-u"), json!("-c")]);
    assert_eq!(cmdline.len(), 4, "{cmdline:?}");
    let tio_init = calls(&events(&fx, "tio"), "init")[0].clone();
    assert_eq!(tio_init["write_token_reversed"], reversed(WRITE_TOKEN));
    assert_eq!(tio_init["server_url"], "http://192.0.2.1:9");
    assert_eq!(tio_init["env_space_id"], Value::Null);
    assert_eq!(tio_init["env_server_url"], Value::Null);
    // EMIT-S4: nothing else of the sidecar's environment reaches a child
    // (a destination, a credential, a dashboard, what a library gathers),
    // and Gradio may serve only on loopback, never shared.
    for init in [&wb_init, &tio_init] {
        let env: Vec<&str> = init["env_names"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        for leak in [
            "TRACKIO_WRITE_TOKEN",
            "TRACKIO_WEBHOOK_URL",
            "TRACKIO_BUCKET_ID",
            "SYSTEM",
            "HF_TOKEN",
            "WANDB__DISABLE_STATS",
            "BLUT_TEST_WANDB_KEY",
            "BLUT_TEST_WRITE_TOKEN",
            "LAMU_TRAIN_DATA_DIR",
        ] {
            assert!(!env.contains(&leak), "{leak} in {env:?}");
        }
        assert!(env.contains(&"PATH") && env.contains(&"HOME"), "{env:?}");
    }
    assert_eq!(tio_init["env_gradio_share"], "False");
    assert_eq!(tio_init["env_gradio_server_name"], "127.0.0.1");

    // Nowhere on disk, and not in what the sidecar printed.
    let mut files = Vec::new();
    walk(fx.dir.path(), &mut files);
    assert!(files.iter().any(|f| f.ends_with("bridge.log")), "{files:?}");
    for file in files {
        let text = String::from_utf8_lossy(&std::fs::read(&file).unwrap()).into_owned();
        for secret in [WANDB_KEY, WRITE_TOKEN] {
            assert!(!text.contains(secret), "{secret} in {}", file.display());
        }
    }
    for secret in [WANDB_KEY, WRITE_TOKEN] {
        assert!(!stdout.contains(secret) && !stderr.contains(secret));
    }

    // An unset credential stops the sink before its child starts.
    let out = Command::new(env!("CARGO_BIN_EXE_blut-track"))
        .args(["sync", "--all", "--config"])
        .arg(&config)
        .env("HOME", &home)
        .env("XDG_STATE_HOME", fx.dir.path().join("other-state"))
        .env("LAMU_TRAIN_DATA_DIR", &fx.data)
        .env("LAMU_TRAIN_JOBS_DIR", &fx.jobs)
        .env_remove("BLUT_TEST_WANDB_KEY")
        .env_remove("BLUT_TEST_WRITE_TOKEN")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("credential \"BLUT_TEST_WANDB_KEY\" is not set"),
        "{stderr}"
    );
}

// ── doctor and config ────────────────────────────────────────────────

#[test]
fn doctor_checks_python_and_the_library_imports() {
    let fx = Fixture::new();
    let wb = python(&fx, "wb", &[]);
    let tio = python(&fx, "tio", &[]);
    // `-S`: no site-packages, so no real wandb either.
    let bare = fx.dir.path().join("python-bare");
    std::fs::write(&bare, "#!/bin/sh\nexec python3 -S \"$@\"\n").unwrap();
    use std::os::unix::fs::PermissionsExt as _;
    std::fs::set_permissions(&bare, std::fs::Permissions::from_mode(0o755)).unwrap();
    let doctor = |sinks: &str, route: &[&str]| {
        let config = fx.dir.path().join("track.toml");
        std::fs::write(&config, config_text(&fx, sinks, route)).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_blut-track"))
            .args(["doctor", "--config"])
            .arg(&config)
            .env("HOME", fx.dir.path())
            .env("XDG_STATE_HOME", fx.dir.path().join("xdg-state"))
            .env("LAMU_TRAIN_DATA_DIR", &fx.data)
            .env("LAMU_TRAIN_JOBS_DIR", &fx.jobs)
            .output()
            .unwrap();
        (
            out.status.code(),
            String::from_utf8_lossy(&out.stdout).into_owned(),
        )
    };
    let (code, out) = doctor(
        &[
            wandb_sink("wb", &wb, ""),
            trackio_sink("tio", &tio, "space_id = \"a/b\"\n"),
        ]
        .concat(),
        &["wb", "tio"],
    );
    assert_eq!(code, Some(0), "{out}");
    assert!(
        out.contains("sink wb (wandb): on this machine; no credentials; python 3."),
        "{out}"
    );
    assert!(out.contains("wandb 0.0-fake"), "{out}");
    assert!(
        out.contains("sink tio (trackio): off-box: restricted tenants never reach it"),
        "{out}"
    );
    assert!(out.contains("trackio 0.0-fake"), "{out}");

    let (code, out) = doctor(&wandb_sink("wb", &bare, ""), &["wb"]);
    assert_eq!(code, Some(1), "{out}");
    assert!(
        out.contains("import wandb failed: ModuleNotFoundError"),
        "{out}"
    );

    let (code, out) = doctor(
        &wandb_sink("wb", Path::new("/nonexistent/python3"), ""),
        &["wb"],
    );
    assert_eq!(code, Some(1), "{out}");
    assert!(
        out.contains("python /nonexistent/python3 NOT found"),
        "{out}"
    );
}

#[test]
fn bridge_sink_configs_are_checked() {
    let parse = |sink: &str| TrackConfig::parse(&format!("[track]\n[[track.sink]]\n{sink}"));
    assert!(parse("name = \"w\"\nkind = \"wandb\"\n").is_ok());
    assert!(
        parse("name = \"w\"\nkind = \"wandb\"\nsync = \"on-finish\"\nentity = \"team\"\n").is_ok()
    );
    assert!(parse("name = \"t\"\nkind = \"trackio\"\nspace_id = \"user/space\"\n").is_ok());
    for (bad, why) in [
        (
            "name = \"w\"\nkind = \"wandb\"\nsync = \"always\"\n",
            "unknown variant",
        ),
        (
            "name = \"w\"\nkind = \"wandb\"\nmode = \"online\"\n",
            "unknown field",
        ),
        (
            "name = \"w\"\nkind = \"wandb\"\nentity = \"a b\"\n",
            "invalid entity",
        ),
        (
            "name = \"w\"\nkind = \"wandb\"\npython = \"\"\n",
            "interpreter",
        ),
        (
            "name = \"w\"\nkind = \"wandb\"\ntimeout_secs = 0\n",
            "timeout_secs",
        ),
        (
            "name = \"w\"\nkind = \"wandb\"\napi_key = { name = \"K\", restricted = true }\n",
            "restricted",
        ),
        (
            "name = \"t\"\nkind = \"trackio\"\nserver_url = \"http://h:1?write_token=x\"\n",
            "takes no query",
        ),
        (
            "name = \"t\"\nkind = \"trackio\"\nspace_id = \"nouser\"\n",
            "user/space",
        ),
        (
            "name = \"t\"\nkind = \"trackio\"\nwrite_token = { name = \"K\" }\n",
            "needs server_url",
        ),
    ] {
        let err = parse(bad).unwrap_err();
        assert!(err.contains(why), "{bad}: {err}");
    }
}
