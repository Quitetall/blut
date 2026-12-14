// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The MLflow sink against an in-test stub server: create, search, the
//! batch limits, update, a lost link found by tag, a recorded link, the
//! token, and the CLI.
#![cfg(unix)]

mod support;

use serde_json::json;
use support::{Fixture, Stub};

const JOB: &str = "20261210-120000-1";

fn route_all() -> &'static str {
    "\n[[track.route]]\nname = \"all\"\nsinks = [\"lab\"]\n"
}

#[test]
fn a_run_is_created_logged_and_closed() {
    let stub = Stub::start();
    let fx = Fixture::new();
    fx.ledger(&fx.started(
        JOB,
        "research",
        json!({"project": "vision", "group": "g1", "tags": ["fast"]}),
    ));
    fx.params(JOB, json!({"lr": 0.1, "opt": "sgd"}));
    for seq in 1..=3 {
        fx.point(
            JOB,
            seq,
            seq as i64 * 10,
            json!({"loss": 1.0 / seq as f64, "bad": "nan"}),
        );
    }
    let mut poller = fx.poller(fx.config(&[("lab", &stub.url)], route_all()));
    let report = fx.poll(&mut poller);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(report.points, 3);
    {
        let s = stub.lock();
        assert_eq!(s.experiments, vec![("1".to_string(), "vision".to_string())]);
        assert_eq!(s.runs.len(), 1);
        let run = &s.runs[0];
        assert_eq!(run.tags["blut.run_uid"], JOB);
        assert_eq!(run.tags["blut.tenant"], "research");
        assert_eq!(run.tags["blut.experiment"], "lr");
        assert_eq!(run.tags["blut.arm"], "warmup");
        assert_eq!(run.tags["blut.group"], "g1");
        assert_eq!(run.tags["blut.tag.fast"], "true");
        assert_eq!(run.tags["blut.attempt_run_uid"], JOB);
        assert_eq!(run.tags["blut.seq"], "3");
        assert_eq!(run.params["lr"], "0.1");
        assert_eq!(run.params["opt"], "sgd");
        let steps: Vec<i64> = run.metrics.iter().map(|p| p.step).collect();
        assert_eq!(steps, vec![10, 20, 30]);
        assert!(run.metrics.iter().all(|p| p.key == "train/loss"));
        assert_eq!(run.status, "RUNNING");
    }
    assert_eq!(fx.links().len(), 1);
    let link = &fx.links()[0];
    assert!(link.starts_with(&format!("exp link --run-uid {JOB} --root-run-uid {JOB} --sink lab --sink-kind mlflow --external-id run1 --tenant research --json")), "{link}");
    assert!(link.contains("--experiment lr"), "{link}");
    assert!(link.contains("#/experiments/1/runs/run1"), "{link}");

    // Nothing new: no metric batch, no second link.
    let before = stub.lock().count("runs/log-batch");
    fx.poll(&mut poller);
    assert_eq!(stub.lock().count("runs/log-batch"), before);
    assert_eq!(fx.links().len(), 1);

    // It ends: flushed, then closed.
    fx.point(JOB, 4, 40, json!({"loss": 0.1}));
    fx.ledger(&fx.ended(JOB, "completed"));
    let report = fx.poll(&mut poller);
    assert_eq!(report.closed, 1);
    let s = stub.lock();
    let run = &s.runs[0];
    assert_eq!(run.metrics.len(), 4);
    assert_eq!(run.status, "FINISHED");
    assert_eq!(run.end_time, Some((fx.started + 50) * 1000));
    let updates = s.count("runs/update");
    let last_batch = s
        .requests
        .iter()
        .rposition(|r| r.path.ends_with("runs/log-batch"))
        .unwrap();
    let close = s
        .requests
        .iter()
        .rposition(|r| r.path.ends_with("runs/update"))
        .unwrap();
    assert!(last_batch < close, "flush, then close");
    drop(s);
    fx.poll(&mut poller);
    assert_eq!(
        stub.lock().count("runs/update"),
        updates,
        "closed stays closed"
    );
}

#[test]
fn batches_are_chunked_at_the_limits() {
    let stub = Stub::start();
    let fx = Fixture::new();
    fx.ledger(&fx.started(JOB, "research", json!({})));
    let params: serde_json::Map<String, serde_json::Value> =
        (0..250).map(|i| (format!("p{i:03}"), json!(i))).collect();
    fx.params(JOB, serde_json::Value::Object(params));
    for seq in 1..=2500u64 {
        fx.point(JOB, seq, seq as i64, json!({"loss": 1.0}));
    }
    let mut poller = fx.poller(fx.config(&[("lab", &stub.url)], route_all()));
    let report = fx.poll(&mut poller);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    let s = stub.lock();
    let batches: Vec<_> = s
        .requests
        .iter()
        .filter(|r| r.path.ends_with("runs/log-batch"))
        .collect();
    let mut metric_requests = 0;
    let mut param_requests = 0;
    for b in &batches {
        let m = b.body["metrics"].as_array().unwrap().len();
        let p = b.body["params"].as_array().unwrap().len();
        let t = b.body["tags"].as_array().unwrap().len();
        assert!(
            m <= 1000 && p <= 100 && t <= 100 && m + p + t <= 1000,
            "{m} {p} {t}"
        );
        metric_requests += usize::from(m > 0);
        param_requests += usize::from(p > 0);
    }
    assert_eq!(param_requests, 3, "250 params in 100s");
    assert_eq!(metric_requests, 3, "2500 points in 999s, with the seq tag");
    let run = &s.runs[0];
    assert_eq!(run.params.len(), 250);
    assert_eq!(run.metrics.len(), 2500);
    assert_eq!(run.tags["blut.seq"], "2500");
    // A full metric batch is exactly at the total limit.
    assert!(batches.iter().any(|b| {
        b.body["metrics"].as_array().unwrap().len() + b.body["tags"].as_array().unwrap().len()
            == 1000
    }));
}

#[test]
fn params_are_sent_once() {
    let stub = Stub::start();
    let fx = Fixture::new();
    fx.ledger(&fx.started(JOB, "research", json!({})));
    fx.params(JOB, json!({"lr": 0.1}));
    let mut poller = fx.poller(fx.config(&[("lab", &stub.url)], route_all()));
    fx.poll(&mut poller);
    // A later record changes lr and adds wd: only wd goes.
    fx.params(JOB, json!({"lr": 0.2, "wd": 0.01}));
    let report = fx.poll(&mut poller);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    let s = stub.lock();
    assert_eq!(s.runs[0].params["lr"], "0.1");
    assert_eq!(s.runs[0].params["wd"], "0.01");
}

#[test]
fn a_run_without_a_link_is_found_by_its_tag() {
    let stub = Stub::start();
    let fx = Fixture::new();
    let id = stub
        .lock()
        .seed_run("blut", JOB, &[("train/loss", 1), ("train/loss", 2)]);
    fx.ledger(&fx.started(JOB, "research", json!({})));
    for seq in 1..=4u64 {
        fx.point(JOB, seq, seq as i64, json!({"loss": 1.0}));
    }
    let mut poller = fx.poller(fx.config(&[("lab", &stub.url)], route_all()));
    let report = fx.poll(&mut poller);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    let s = stub.lock();
    assert_eq!(s.count("runs/create"), 0, "found, not created");
    assert_eq!(s.count("runs/search"), 1);
    let steps: Vec<i64> = s.run(&id).metrics.iter().map(|p| p.step).collect();
    assert_eq!(steps, vec![1, 2, 3, 4], "no step sent twice");
    drop(s);
    assert!(fx.links()[0].contains(&format!("--external-id {id}")));
}

#[test]
fn a_recorded_link_is_followed() {
    let stub = Stub::start();
    let fx = Fixture::new();
    let id = stub.lock().seed_run("elsewhere", "untagged", &[]);
    fx.exp_ledger(&json!({
        "kind": "tracker_linked", "schema": "blut.exp-ledger/v1", "tenant": "research",
        "at_unix": 1, "run_uid": JOB, "root_run_uid": JOB, "sink": "lab",
        "sink_kind": "mlflow", "external_id": id,
    }));
    fx.ledger(&fx.started(JOB, "research", json!({})));
    fx.point(JOB, 1, 1, json!({"loss": 1.0}));
    let mut poller = fx.poller(fx.config(&[("lab", &stub.url)], route_all()));
    let report = fx.poll(&mut poller);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    let s = stub.lock();
    assert_eq!(s.count("runs/create"), 0);
    assert_eq!(s.count("runs/search"), 0);
    assert_eq!(s.run(&id).metrics.len(), 1);
}

#[test]
fn a_failed_link_sends_nothing_and_is_retried() {
    let stub = Stub::start();
    let fx = Fixture::new();
    fx.ledger(&fx.started(JOB, "research", json!({})));
    fx.point(JOB, 1, 1, json!({"loss": 1.0}));
    std::fs::write(fx.dir.path().join("refuse"), "").unwrap();
    let mut poller = fx.poller(fx.config(&[("lab", &stub.url)], route_all()));
    let report = fx.poll(&mut poller);
    assert_eq!(report.errors.len(), 1, "{:?}", report.errors);
    assert!(report.errors[0].contains("exp link"), "{:?}", report.errors);
    assert_eq!(stub.lock().runs[0].metrics.len(), 0);
    std::fs::remove_file(fx.dir.path().join("refuse")).unwrap();
    let report = fx.poll(&mut poller);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(stub.lock().runs.len(), 1, "the same run, opened once");
    assert_eq!(stub.lock().runs[0].metrics.len(), 1);
    assert_eq!(fx.links().len(), 1);
}

#[test]
fn routes_and_mirror_pick_the_sinks() {
    let stub = Stub::start();
    let fx = Fixture::new();
    fx.ledger(&fx.started("J1", "research", json!({})));
    fx.ledger(&fx.started("J2", "other", json!({})));
    fx.ledger(&fx.started("J3", "other", json!({"mirror": ["lab"]})));
    fx.ledger(&fx.started("J4", "other", json!({"mirror": ["nowhere"]})));
    let mut poller = fx.poller(fx.config(
        &[("lab", &stub.url)],
        "\n[[track.route]]\nname = \"r\"\nsinks = [\"lab\"]\ntenant = \"research\"\n",
    ));
    let report = fx.poll(&mut poller);
    assert_eq!(report.errors.len(), 1, "{:?}", report.errors);
    assert!(report.errors[0].contains("unknown sink \"nowhere\""));
    let s = stub.lock();
    let roots: Vec<&str> = s
        .runs
        .iter()
        .map(|r| r.tags["blut.run_uid"].as_str())
        .collect();
    assert_eq!(roots, vec!["J1", "J3"]);
}

#[test]
fn runs_from_before_the_state_wait_for_sync_all() {
    let stub = Stub::start();
    let mut fx = Fixture::new();
    fx.started = 1;
    fx.ledger(&fx.started(JOB, "research", json!({})));
    let mut poller = fx.poller(fx.config(&[("lab", &stub.url)], route_all()));
    let report = fx.poll(&mut poller);
    assert_eq!(report.runs, 0);
    assert!(stub.lock().runs.is_empty());
    let report = poller
        .poll_once(&blut_track::PollOptions::new().only(JOB))
        .unwrap();
    assert_eq!(report.runs, 1);
    assert_eq!(stub.lock().runs.len(), 1);
}

#[test]
fn the_cli_resolves_the_token_at_send_time_and_never_stores_it() {
    let stub = Stub::start();
    let fx = Fixture::new();
    fx.ledger(&fx.started(JOB, "research", json!({})));
    fx.point(JOB, 1, 1, json!({"loss": 1.0}));
    let config = fx.dir.path().join("track.toml");
    std::fs::write(
        &config,
        format!(
            "[track]\nblut = {:?}\n\n[[track.sink]]\nname = \"lab\"\nkind = \"mlflow\"\nurl = {:?}\ntoken = {{ name = \"BLUT_TRACK_TEST_TOKEN\" }}\n{}",
            fx.blut.display().to_string(),
            stub.url,
            route_all()
        ),
    )
    .unwrap();
    let xdg_state = fx.dir.path().join("xdg-state");
    let run = |token: Option<&str>| {
        let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_blut-track"));
        cmd.args(["sync"])
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .env("HOME", fx.dir.path())
            .env("BLUT_TRACK_CONFIG", &config)
            .env("XDG_STATE_HOME", &xdg_state)
            .env("LAMU_TRAIN_DATA_DIR", &fx.data)
            .env("LAMU_TRAIN_JOBS_DIR", &fx.jobs);
        if let Some(token) = token {
            cmd.env("BLUT_TRACK_TEST_TOKEN", token);
        }
        cmd.output().unwrap()
    };
    let out = run(None);
    assert_eq!(out.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("BLUT_TRACK_TEST_TOKEN\" is not set"),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        stub.lock().requests.is_empty(),
        "nothing sent without the token"
    );
    let out = run(Some("s3cret-value"));
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let s = stub.lock();
    assert!(!s.requests.is_empty());
    assert!(
        s.requests
            .iter()
            .all(|r| r.authorization.as_deref() == Some("Bearer s3cret-value"))
    );
    assert_eq!(s.runs[0].metrics.len(), 1);
    drop(s);
    let state =
        std::fs::read_to_string(xdg_state.join("blut-track").join("track-state.json")).unwrap();
    assert!(!state.contains("s3cret"), "the token is never written");

    // status reads the state with no network; doctor checks the config.
    let status = std::process::Command::new(env!("CARGO_BIN_EXE_blut-track"))
        .args(["status"])
        .env_clear()
        .env("XDG_STATE_HOME", &xdg_state)
        .output()
        .unwrap();
    assert!(status.status.success());
    assert!(String::from_utf8_lossy(&status.stdout).contains(&format!("{JOB} -> lab: run1")));
    let bad = fx.dir.path().join("bad.toml");
    std::fs::write(&bad, "[track]\nnope = 1\n").unwrap();
    let doctor = std::process::Command::new(env!("CARGO_BIN_EXE_blut-track"))
        .args(["--config"])
        .arg(&bad)
        .arg("doctor")
        .env_clear()
        .env("HOME", fx.dir.path())
        .output()
        .unwrap();
    assert_eq!(
        doctor.status.code(),
        Some(2),
        "a bad config is a usage error"
    );
}
