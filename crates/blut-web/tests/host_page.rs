// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The Computer page (docs/GUI.md, "The Computer page") against a fake CLI:
//! `GET /api/host/presence` serves `blut host presence show --json` read
//! into typed structs, its GPU jobs through the export boundary; `POST
//! /api/host/presence` turns one typed request into one argv; the page's
//! scripts render every state and send the body each button names (run
//! under node); and `blut-web open` starts a server and prints the page's
//! URL with a token that server takes.
//!
//! The fake CLI is one script, hard-linked into each fixture's directory as
//! `blut`: it finds its fixture from `$0`, records every call there, and
//! answers from the files the test puts there (`show.json`, `set.json`,
//! `show-exit`, `sleep`). A hard link is the same file, so no test writes an
//! executable another thread might be starting.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use blut_web::gui::security::LaunchToken;
use blut_web::gui::{GuiConfig, GuiState};
use serde_json::{Value, json};
use tower::util::ServiceExt;

const HEX: &str = "c0ffee00112233445566778899aabbccddeeff00112233445566778899aabbcc";
const HOST: &str = "127.0.0.1:7838";
/// The name a TLS proxy serves a GUI that clients on other machines may use
/// by (`--public-origin`).
const PUBLIC: &str = "blut.example";

/// Jobs of [`stores`]: two open, two in a clinical tenant (withheld).
const OPEN_A: &str = "20261222-010000-000000001";
const OPEN_B: &str = "20261222-010000-000000002";
const CLINICAL_A: &str = "20261222-010000-000000008";
const CLINICAL_B: &str = "20261222-010000-000000009";

/// A clock for the page's tests: 2026-12-23 21:00:00 UTC.
const NOW: u64 = 1_798_059_600_000;

const FAKE_CLI: &str = r#"#!/bin/sh
fx=$(dirname "$0")
if [ "$(basename "$0")" = xdg-open ]; then
  for a in "$@"; do printf '%s\n' "$a"; done > "$fx/xdg-open.args"
  exit 0
fi
{ echo "---"; for a in "$@"; do printf '%s\n' "$a"; done; } >> "$fx/calls"
if [ -e "$fx/sleep" ]; then sleep "$(cat "$fx/sleep")"; fi
case "$3" in
  show)
    cat "$fx/show.json" 2>/dev/null
    exit "$(cat "$fx/show-exit" 2>/dev/null || echo 0)" ;;
  set)
    if [ -e "$fx/set.json" ]; then cat "$fx/set.json"; else
      printf '{"schema":"blut.presence-set-result/v1","state":"%s","since_unix_ms":1,"until_unix_ms":%s}\n' "$4" "1798070400000"
    fi
    exit "$(cat "$fx/set-exit" 2>/dev/null || echo 0)" ;;
  clear)
    echo '{"schema":"blut.presence-clear-result/v1","cleared":true}' ;;
esac
"#;

/// The stores the export boundary reads in this test binary, set before any
/// test builds an app: [`OPEN_A`] and [`OPEN_B`] in `default`, with the v2
/// custody records their launches wrote (docs/EXPORT_BOUNDARY.md §6.2), the
/// clinical ones in `clinical/icu`.
fn stores() -> &'static Path {
    static STORES: OnceLock<PathBuf> = OnceLock::new();
    STORES.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("host-page-stores-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for (job, tenant) in [
            (OPEN_A, "default"),
            (OPEN_B, "default"),
            (CLINICAL_A, "clinical/icu"),
            (CLINICAL_B, "clinical/icu"),
        ] {
            let job_dir = dir.join("train-jobs").join(job);
            std::fs::create_dir_all(&job_dir).unwrap();
            std::fs::write(job_dir.join("tenant"), tenant).unwrap();
        }
        let lineage = blut::lineage_db::LineageDb::open_at(dir.join("lineage.db")).unwrap();
        for job in [OPEN_A, OPEN_B] {
            lineage
                .record_open_custody(&dir.join("train-jobs").join(job))
                .unwrap();
        }
        for (key, value) in [
            ("BLUT_TRAIN_DATA_DIR", dir.clone()),
            ("BLUT_TRAIN_JOBS_DIR", dir.join("train-jobs")),
            ("BLUT_REGISTRY_DB", dir.join("registry.db")),
            ("BLUT_MEMORY_DB", dir.join("conversations.db")),
            ("BLUT_OUTSIDE_DIR", dir.join("outside")),
        ] {
            // SAFETY: set once, by the first fixture, before any test of
            // this binary builds an app or reads these.
            unsafe { std::env::set_var(key, value) };
        }
        // One outside job of the slot wrappers, waiting, its wrapper this
        // test process (alive while the tests run).
        let note = blut::queue::outside::Note {
            id: "outside-1".into(),
            pool: "oneoff".into(),
            pid: std::process::id(),
            command: ["cargo", "test", "-p", OUTSIDE_SECRET]
                .map(String::from)
                .to_vec(),
            cwd: Some(PathBuf::from(format!(
                "/home/someone/{OUTSIDE_SECRET}-folder"
            ))),
            ..Default::default()
        };
        blut::queue::outside::note_at(
            &dir.join("outside"),
            blut::queue::outside::Phase::Wait,
            &note,
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_millis() as u64,
        )
        .unwrap();
        dir
    })
}

/// A word only the planted outside job holds: its command and its folder.
const OUTSIDE_SECRET: &str = "outside-secret-crate";

/// The fake CLI, written once, in the directory the fixtures are made in.
fn fake_cli() -> &'static Path {
    static CLI: OnceLock<PathBuf> = OnceLock::new();
    CLI.get_or_init(|| {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("host-page-fake-cli-{}.sh", std::process::id()));
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, FAKE_CLI).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        std::fs::rename(&tmp, &path).unwrap();
        path
    })
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    /// `--computer`: the controls alone, on loopback: only this machine
    /// reaches them.
    Alone,
    /// `--workspace`: with the GUI, on loopback, without
    /// `--allow-remote-gui`: only this machine reaches them.
    Gui,
    /// `--workspace --allow-remote-gui --public-origin https://blut.example`
    /// on loopback: behind a TLS proxy on this machine, every remote client
    /// arrives as a loopback peer.
    Proxy,
    /// `--workspace --allow-remote-gui` on the wildcard address: a bind other
    /// machines reach.
    Wide,
    /// The controls alone on loopback, beside a GUI with
    /// `--allow-remote-gui` (`build_app_with` given both).
    AloneBesideRemote,
    /// Neither: the controls are off.
    Off,
}

impl Mode {
    /// Whether only this machine can reach the server.
    fn local(self) -> bool {
        matches!(self, Mode::Alone | Mode::Gui)
    }
}

struct Fixture {
    _dir: tempfile::TempDir,
    root: PathBuf,
    audit: PathBuf,
    app: axum::Router,
    /// The `Host` and `Origin` a client of this server sends.
    host: &'static str,
    origin: &'static str,
}

/// A store with a viewer and an operator token, and an operator token that
/// takes the launch token's id (`gui-launch`), which a store may.
fn store() -> blut::rbac::TokenStore {
    blut::rbac::TokenStore::parse(&format!(
        "[[token]]\nid=\"viewer\"\nhash=\"{}\"\nrole=\"viewer\"\ntenant=\"default\"\n\
         [[token]]\nid=\"op\"\nhash=\"{}\"\nrole=\"operator\"\ntenant=\"default\"\n\
         [[token]]\nid=\"{}\"\nhash=\"{}\"\nrole=\"operator\"\ntenant=\"default\"\n",
        blut::rbac::hash_token("viewer-secret"),
        blut::rbac::hash_token("op-secret"),
        blut_web::gui::security::LAUNCH_PRINCIPAL,
        blut::rbac::hash_token("namesake-secret"),
    ))
    .unwrap()
}

fn fixture_with(mode: Mode, timeout: Option<Duration>) -> Fixture {
    fixture_timed(mode, timeout, None)
}

/// [`fixture_with`], a change's body given `body` to arrive.
fn fixture_timed(mode: Mode, timeout: Option<Duration>, body: Option<Duration>) -> Fixture {
    stores();
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let cli = root.join("blut");
    std::fs::hard_link(fake_cli(), &cli).unwrap();
    let audit = root.join("state").join("audit.jsonl");
    let state = blut_web::AppState {
        tokens: Some(std::sync::Arc::new(store())),
        lineage_path: None,
        cli,
        audit_path: audit.clone(),
        triggers: Default::default(),
    };
    let token = LaunchToken::from_hex(HEX).unwrap();
    let standalone = |state: &blut_web::AppState| {
        let mut computer =
            blut_web::host::Computer::standalone(state, HOST.parse().unwrap(), token.clone())
                .unwrap();
        if let Some(t) = timeout {
            computer = computer.with_timeout(t);
        }
        if let Some(t) = body {
            computer = computer.with_body_timeout(t);
        }
        computer
    };
    let gui = |state: &blut_web::AppState, bind: &str, allow_remote: bool| {
        let workspace = root.join("ws");
        std::fs::create_dir_all(&workspace).unwrap();
        GuiState::new(
            state,
            GuiConfig {
                workspace,
                bind: bind.parse().unwrap(),
                allow_remote,
                public_origin: allow_remote.then(|| format!("https://{PUBLIC}")),
                dsl: PathBuf::from("blut-dsl"),
            },
            token.clone(),
        )
        .unwrap()
    };
    let app = match mode {
        Mode::Alone => {
            let computer = standalone(&state);
            assert!(computer.is_local());
            blut_web::build_app_with(state, None, Some(computer))
        }
        Mode::AloneBesideRemote => {
            let computer = standalone(&state);
            assert!(computer.is_local(), "local alone");
            let gui = gui(&state, HOST, true);
            blut_web::build_app_with(state, Some(gui), Some(computer))
        }
        Mode::Gui => {
            let gui = gui(&state, HOST, false);
            blut_web::build_app(state, Some(gui))
        }
        Mode::Proxy => {
            let gui = gui(&state, HOST, true);
            blut_web::build_app(state, Some(gui))
        }
        Mode::Wide => {
            let gui = gui(&state, "0.0.0.0:7838", true);
            blut_web::build_app(state, Some(gui))
        }
        Mode::Off => blut_web::build_app(state, None),
    };
    // A client of a GUI other machines may use comes through its public name;
    // the controls alone answer to loopback names only.
    let (host, origin) = match mode {
        Mode::Proxy | Mode::Wide => (PUBLIC, "https://blut.example"),
        _ => (HOST, "http://127.0.0.1:7838"),
    };
    Fixture {
        _dir: dir,
        root,
        audit,
        app,
        host,
        origin,
    }
}

fn fixture(mode: Mode) -> Fixture {
    fixture_with(mode, None)
}

impl Fixture {
    fn put(&self, name: &str, text: &str) {
        std::fs::write(self.root.join(name), text).unwrap();
    }

    /// Every call the fake CLI got, each as its argv.
    fn calls(&self) -> Vec<Vec<String>> {
        let text = std::fs::read_to_string(self.root.join("calls")).unwrap_or_default();
        text.split("---\n")
            .filter(|c| !c.is_empty())
            .map(|c| c.lines().map(String::from).collect())
            .collect()
    }

    fn audit_rows(&self) -> Vec<Value> {
        std::fs::read_to_string(&self.audit)
            .unwrap_or_default()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    async fn send(&self, req: Request<Body>) -> (StatusCode, String) {
        let res = self.app.clone().oneshot(req).await.unwrap();
        let status = res.status();
        let bytes = axum::body::to_bytes(res.into_body(), 8 << 20)
            .await
            .unwrap();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(!text.contains(HEX), "an answer carries the launch token");
        (status, text)
    }

    async fn call(
        &self,
        method: &str,
        uri: &str,
        body: Option<&str>,
        bearer: Option<&str>,
    ) -> (StatusCode, String) {
        self.call_with(method, uri, body, bearer, &[]).await
    }

    /// [`Fixture::call`], with the headers `extra` too.
    async fn call_with(
        &self,
        method: &str,
        uri: &str,
        body: Option<&str>,
        bearer: Option<&str>,
        extra: &[(&str, &str)],
    ) -> (StatusCode, String) {
        let mut req = Request::builder()
            .method(method)
            .uri(uri)
            .header("host", self.host)
            .header("origin", self.origin)
            .header("sec-fetch-site", "same-origin");
        for (name, value) in extra {
            req = req.header(*name, *value);
        }
        if let Some(b) = bearer {
            req = req.header(header::AUTHORIZATION, format!("Bearer {b}"));
        }
        let req = match body {
            Some(b) => req
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(b.to_string())),
            None => req.body(Body::empty()),
        }
        .unwrap();
        self.send(req).await
    }

    async fn show(&self) -> (StatusCode, Value) {
        let (status, text) = self
            .call("GET", "/api/host/presence", None, Some(HEX))
            .await;
        (status, serde_json::from_str(&text).unwrap_or(Value::Null))
    }

    async fn change(&self, body: Value) -> (StatusCode, Value) {
        let (status, text) = self
            .call(
                "POST",
                "/api/host/presence",
                Some(&body.to_string()),
                Some(HEX),
            )
            .await;
        (status, serde_json::from_str(&text).unwrap_or(Value::Null))
    }
}

// ── fixture views ──────────────────────────────────────────────────

fn job(id: &str, state: &str, extra: Value) -> Value {
    let mut j = json!({
        "job": id,
        "node": "train",
        "gpus": [0],
        "class": "batch",
        "preemptible": true,
        "drain": true,
        "state": state,
        "release": null,
        "release_requested_unix_ms": null,
        "checkpoint": {
            "schema": "blut.checkpoint-status/v1",
            "step": 1200,
            "last_checkpoint_step": 1000,
            "last_checkpoint_unix_ms": NOW - 12 * 60 * 1000,
            "next_checkpoint_step": 1500,
            "next_checkpoint_eta_unix_ms": NOW + 6 * 60 * 1000,
            "updated_unix_ms": NOW - 5000
        },
        "lose_if_now_secs": 720,
        "next_checkpoint_in_secs": 360
    });
    for (k, v) in extra.as_object().unwrap() {
        j[k] = v.clone();
    }
    j
}

fn view(state: &str, extra: Value, jobs: Vec<Value>) -> Value {
    let mut v = json!({
        "schema": "blut.presence-show/v1",
        "configured": true,
        "state": state,
        "source": "live",
        "since_unix_ms": NOW - 3_600_000,
        "profile": state,
        "why": "idle 2s, unlocked",
        "frozen": 0,
        "next": {"state": state, "why": "same"},
        "gpu_jobs": jobs
    });
    for (k, val) in extra.as_object().unwrap() {
        v[k] = val.clone();
    }
    v
}

/// Every state the page shows, by name.
fn states() -> Vec<(&'static str, Value)> {
    let override_until = NOW + 3 * 3_600_000;
    vec![
        (
            "off",
            json!({"schema": "blut.presence-show/v1", "configured": false}),
        ),
        (
            "unknown",
            view("unknown", json!({"why": "no reading yet"}), vec![]),
        ),
        (
            "away-training",
            view("away", json!({}), vec![job(OPEN_A, "running", json!({}))]),
        ),
        (
            "present-draining",
            view(
                "present",
                json!({
                    "source": "override",
                    "override_until_unix_ms": override_until,
                    "release": "next-checkpoint",
                    "caps": {"classes": ["batch"], "gpu": 0, "batch": {"gpu": 0}}
                }),
                vec![job(
                    OPEN_A,
                    "draining",
                    json!({
                        "release": "next-checkpoint",
                        "release_requested_unix_ms": NOW - 60_000
                    }),
                )],
            ),
        ),
        (
            "game-stopping",
            view(
                "present",
                json!({
                    "profile": "game",
                    "trigger": {"trigger": "gamemode", "profile": "game",
                                "since_unix_ms": NOW - 30_000, "seen_unix_ms": NOW,
                                "why": "gamemoded reports a game"},
                    "rule": {"by": "trigger", "why": "trigger gamemode: gamemoded reports a game",
                             "mode": "auto", "mode_source": "set", "paused": false}
                }),
                vec![job(OPEN_A, "stopping", json!({"release": "now"}))],
            ),
        ),
        (
            "present-waiting",
            view(
                "present",
                json!({}),
                vec![job(
                    OPEN_A,
                    "waiting_for_gpu",
                    json!({"lose_if_now_secs": null}),
                )],
            ),
        ),
        (
            "away-resuming",
            view("away", json!({}), vec![job(OPEN_A, "resuming", json!({}))]),
        ),
        (
            "present-mixed",
            view(
                "present",
                json!({}),
                vec![
                    job(
                        OPEN_A,
                        "draining",
                        json!({"release": "next-checkpoint", "drain": false}),
                    ),
                    job(
                        OPEN_B,
                        "running",
                        json!({
                            "preemptible": false, "checkpoint": null,
                            "lose_if_now_secs": null, "next_checkpoint_in_secs": null
                        }),
                    ),
                ],
            ),
        ),
        // What the GPU-release engine prints (docs/PARTICIPATION.md P12).
        (
            "engine-p12",
            view(
                "present",
                json!({
                    "source": "override",
                    "override_until_unix_ms": NOW + 3_600_000,
                    "override": {"state": "present", "since_unix_ms": NOW - 60_000,
                                 "until_unix_ms": NOW + 3_600_000, "by": "brian",
                                 "release": "next-checkpoint", "reason": "games"},
                    "release": {"mode": "next-checkpoint", "source": "override"},
                    "profiles": [
                        {"name": "present", "caps_gpu": true, "summary": "batch, ci: gpu 0"},
                        {"name": "away", "caps_gpu": false, "summary": "no caps"}
                    ],
                    "drain_max_secs": 1800,
                    "preempt_grace_secs": 30,
                    "participation": {"x": 1}
                }),
                vec![job(
                    OPEN_A,
                    "stopping",
                    json!({
                        "node": 0, "gpus": 1, "drain": false, "release": "graceful",
                        "release_asked": "next-checkpoint",
                        "release_fallback": "the command cannot drain",
                        "release_deadline_unix_ms": NOW + 30_000
                    }),
                )],
            ),
        ),
    ]
}

/// The served view of `fixture` for `shown`, with the clock set to [`NOW`]
/// for the page.
async fn served(fx: &Fixture, shown: &Value) -> Value {
    fx.put("show.json", &shown.to_string());
    let (status, mut body) = fx.show().await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body["now_unix_ms"].as_u64().unwrap() > NOW - 86_400_000 * 365);
    body["now_unix_ms"] = json!(NOW);
    body
}

// ── the page's scripts, under node ─────────────────────────────────

/// The page's first inline script: the pure functions.
fn pure_script() -> String {
    let page = blut_web::host::page::template();
    let start = page.find("<script>").unwrap() + "<script>".len();
    let end = start + page[start..].find("</script>").unwrap();
    let script = &page[start..end];
    assert!(!script.contains("document"), "the first script has no DOM");
    script.to_string()
}

/// Run `code` after the page's pure script under node (in UTC), and parse
/// what it prints. node is a test dependency of this crate, as for
/// pages.rs; `BLUT_WEB_SKIP_JS=1` skips these on a machine without it.
fn node(code: &str) -> Option<Value> {
    if std::env::var_os("BLUT_WEB_SKIP_JS").is_some() {
        eprintln!("BLUT_WEB_SKIP_JS is set: the page's scripts are not run");
        return None;
    }
    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(format!("{}\n{code}", pure_script()))
        .env("TZ", "UTC")
        .output()
        .unwrap_or_else(|e| panic!("node is needed ({e}); set BLUT_WEB_SKIP_JS=1 to skip"));
    assert!(
        out.status.success(),
        "node failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    Some(serde_json::from_slice(&out.stdout).unwrap())
}

/// The page over the typed view a server other machines may reach serves.
#[tokio::test]
async fn the_page_renders_every_state_from_fixture_json() {
    let fx = fixture(Mode::Proxy);
    let mut views = serde_json::Map::new();
    for (name, shown) in states() {
        views.insert(name.into(), served(&fx, &shown).await);
    }
    let Some(models) = node(&format!(
        "const views = {};\nconst out = {{}};\n\
         for (const k of Object.keys(views)) {{ const m = model(views[k]); m.confirm = confirmText(m); out[k] = m; }}\n\
         console.log(JSON.stringify(out));",
        Value::Object(views)
    )) else {
        return;
    };
    let m = |name: &str| &models[name];
    let text = |v: &Value| v.to_string();

    assert_eq!(m("off")["configured"], false);
    assert_eq!(m("off")["presence"][0], "Presence is off");
    assert!(text(&m("off")["gpu"]).contains("no [presence]"));

    assert_eq!(m("unknown")["presence"], json!(["Unknown", "tone-muted"]));
    assert!(text(&m("unknown")["gpu"]).contains("No training"));
    assert_eq!(m("unknown")["jobs"], json!([]));

    let away = m("away-training");
    assert_eq!(away["presence"], json!(["Away", "tone-info"]));
    assert_eq!(away["gpu"], "Training has the GPU.");
    let j = &away["jobs"][0];
    assert_eq!(j["title"], format!("{OPEN_A} / train"));
    assert_eq!(j["state"], "training");
    assert_eq!(
        j["facts"],
        json!([
            "last checkpoint 12 min ago (20:48)",
            "next checkpoint in ~6 min",
            "class batch"
        ])
    );
    assert_eq!(j["loss"], "Now would lose about 12 min of work.");
    assert_eq!(j["stopNow"], false);
    assert_eq!(away["worstLoss"], 720);
    assert!(text(&away["confirm"]).contains("about 12 min of work"));

    let draining = m("present-draining");
    assert_eq!(draining["presence"], json!(["Present", "tone-ok"]));
    assert_eq!(
        draining["gpu"],
        "Training gives the GPU back at its next checkpoint, in ~6 min."
    );
    let facts = text(&draining["facts"]);
    assert!(facts.contains("present until 00:00 (3 h left)"), "{facts}");
    assert!(
        facts.contains("training stops at its next checkpoint"),
        "{facts}"
    );
    assert!(
        facts.contains("batch: gpu 0; classes batch; gpu 0"),
        "{facts}"
    );
    assert_eq!(
        draining["jobs"][0]["state"],
        "stopping at its next checkpoint"
    );
    assert_eq!(draining["jobs"][0]["stopNow"], true);
    assert!(
        text(&draining["jobs"][0]["facts"])
            .contains("giving the GPU up at its next checkpoint, asked 1 min ago")
    );
    assert_eq!(draining["overrideLeftSecs"], 3 * 3600);
    assert_eq!(draining["fast"], true);

    let game = m("game-stopping");
    // A trigger's why is free text: it does not leave the box.
    let facts = text(&game["facts"]);
    assert!(facts.contains("gamemode selects game"), "{facts}");
    assert!(!facts.contains("gamemoded reports"), "{facts}");
    // The rule in force (P16) leaves as words; its why does not leave.
    assert!(
        facts.contains("[\"rule\",\"by trigger (mode auto, set live)\"]"),
        "{facts}"
    );
    assert_eq!(
        game["gpu"],
        "Training is stopping: the GPU is nearly yours."
    );
    assert_eq!(game["jobs"][0]["state"], "stopping");
    assert_eq!(
        game["jobs"][0]["stopNow"], false,
        "already stopping at once"
    );

    let waiting = m("present-waiting");
    assert_eq!(waiting["gpu"], "The GPU is yours: training waits for it.");
    assert_eq!(waiting["jobs"][0]["state"], "paused: waiting for the GPU");
    assert_eq!(
        waiting["jobs"][0]["loss"],
        "It is not using the GPU: nothing to lose."
    );
    assert_eq!(waiting["worstLoss"], 0);

    let resuming = m("away-resuming");
    assert_eq!(resuming["gpu"], "Training is taking the GPU back.");
    assert_eq!(
        resuming["jobs"][0]["state"],
        "resuming from its last checkpoint"
    );

    let mixed = m("present-mixed");
    assert!(text(&mixed["jobs"][0]["facts"]).contains("cannot wait for a checkpoint"));
    assert_eq!(mixed["jobs"][1]["title"], format!("{OPEN_B} / train"));
    assert!(text(&mixed["jobs"][1]["loss"]).contains("cannot be stopped for you"));
    assert!(text(&mixed["jobs"][1]["facts"]).contains("no checkpoint reported yet"));
    assert_eq!(mixed["jobs"][1]["stopNow"], false);

    let p12 = m("engine-p12");
    let facts = text(&p12["facts"]);
    // Who set the override, their reason and a profile's summary are free
    // text: none leaves the box.
    assert!(facts.contains("present until 22:00 (1 h left)"), "{facts}");
    for free in ["brian", "games", "batch, ci: gpu 0", "idle 2s"] {
        assert!(!facts.contains(free), "{free} left: {facts}");
    }
    assert!(
        facts.contains("training stops at its next checkpoint (override)"),
        "{facts}"
    );
    let job = &p12["jobs"][0];
    assert_eq!(job["title"], format!("{OPEN_A} / node 0"));
    let jf = text(&job["facts"]);
    // A fallback that is not the engine's one reason leaves as fixed text.
    assert!(
        jf.contains(
            "it stops at the end of its current step instead: it cannot release the GPU as asked"
        ),
        "{jf}"
    );
    assert!(!jf.contains("the command cannot drain"), "{jf}");
    assert!(
        jf.contains("stops harder at 21:00 if still running"),
        "{jf}"
    );
    assert!(!jf.contains("cannot wait for a checkpoint"), "{jf}");
    assert_eq!(job["stopNow"], true);
    assert!(
        text(&p12["takeNextNote"]).contains("if none comes within 30 min, it is asked to stop"),
        "{}",
        p12["takeNextNote"]
    );
    assert_eq!(
        m("away-training")["takeNextNote"],
        "training stops at its next checkpoint: no work lost"
    );
}

#[tokio::test]
async fn the_page_has_every_control_and_no_confirm_dialog() {
    let fx = fixture(Mode::Off);
    let (status, html) = fx.call("GET", "/host", None, None).await;
    assert_eq!(status, StatusCode::OK);
    for id in [
        "take-next",
        "take-now",
        "give-back",
        "automatic",
        "confirm-yes",
        "confirm-no",
        "until",
    ] {
        assert!(html.contains(&format!("id=\"{id}\"")), "{id}");
    }
    for label in [
        "Use the GPU at the next checkpoint",
        "Use the GPU now",
        "Give it back to training",
        "Stop now instead",
        "1 hour",
        "3 hours",
        "at most 24 hours",
    ] {
        assert!(html.contains(label), "{label}");
    }
    assert!(
        !html.contains("confirm("),
        "the page asks in the page, never with confirm()"
    );
    assert!(!html.contains("innerHTML"), "data is never parsed as HTML");
    assert!(!html.contains("alert("));
}

#[test]
fn the_duration_picker_stays_within_a_day() {
    let Some(out) = node(&format!(
        "const now = {NOW};\nconsole.log(JSON.stringify([\
           forSecs('1h', '', now), forSecs('3h', '', now),\
           forSecs('until', '23:30', now), forSecs('until', '07:00', now),\
           forSecs('until', '21:00', now), forSecs('until', '20:59', now),\
           forSecs('until', '21:00', now + 30000), forSecs('until', '25:00', now),\
           forSecs('until', '', now), forSecs('soon', '', now)]));"
    )) else {
        return;
    };
    assert_eq!(
        out,
        json!([
            3600, 10800, 9000, 36000, 86400, 86340, 86370, null, null, null
        ])
    );
}

#[tokio::test]
async fn every_button_sends_its_argv() {
    let Some(bodies) = node(
        "console.log(JSON.stringify(['take-next', 'take-now', 'give-back', 'automatic', 'nope']\
           .map((k) => changeBody(k, 10800))));",
    ) else {
        return;
    };
    let fx = fixture(Mode::Alone);
    let reason = "blut-web Computer page (gui-launch)";
    let want: [&[&str]; 4] = [
        &[
            "host",
            "presence",
            "set",
            "present",
            "--for",
            "10800s",
            "--release",
            "next-checkpoint",
            "--reason",
            reason,
            "--json",
        ],
        &[
            "host",
            "presence",
            "set",
            "present",
            "--for",
            "10800s",
            "--release",
            "now",
            "--reason",
            reason,
            "--json",
        ],
        &[
            "host", "presence", "set", "away", "--for", "10800s", "--reason", reason, "--json",
        ],
        &["host", "presence", "clear", "--json"],
    ];
    for (i, argv) in want.iter().enumerate() {
        let (status, answer) = fx.change(bodies[i].clone()).await;
        assert_eq!(status, StatusCode::OK, "{} {answer}", bodies[i]);
        assert_eq!(answer["ok"], true);
        let calls = fx.calls();
        assert_eq!(calls.last().unwrap(), argv, "{}", bodies[i]);
    }
    assert_eq!(bodies[4], Value::Null, "an unknown button sends nothing");
    let (_, answer) = fx
        .change(json!({"action": "take", "release": "now", "for_secs": 3600}))
        .await;
    assert_eq!(answer["state"], "present");
    assert_eq!(answer["until_unix_ms"], 1_798_070_400_000u64);
    assert_eq!(answer["release"], "now");
    // Every change is on the audit record as `host_presence`.
    let rows = fx.audit_rows();
    assert_eq!(rows.len(), 5);
    assert!(
        rows.iter()
            .all(|r| r["action"] == "host_presence" && r["allowed"] == true)
    );
}

#[tokio::test]
async fn a_pending_drain_can_be_stopped_now() {
    let fx = fixture(Mode::Alone);
    let draining = states()
        .into_iter()
        .find(|(n, _)| *n == "present-draining")
        .unwrap()
        .1;
    let shown = served(&fx, &draining).await;
    // What the page does on "Stop now instead": the rest of the override,
    // at once.
    let Some(body) = node(&format!(
        "const m = model({shown});\n\
         if (!m.jobs[0].stopNow) throw new Error('no stop-now button');\n\
         console.log(JSON.stringify(changeBody('take-now', m.overrideLeftSecs)));"
    )) else {
        return;
    };
    assert_eq!(
        body,
        json!({"action": "take", "release": "now", "for_secs": 10800})
    );
    let (status, _) = fx.change(body).await;
    assert_eq!(status, StatusCode::OK);
    let last = fx.calls().last().unwrap().clone();
    assert_eq!(
        last[..8],
        [
            "host",
            "presence",
            "set",
            "present",
            "--for",
            "10800s",
            "--release",
            "now"
        ]
    );
}

// ── refusals ───────────────────────────────────────────────────────

#[tokio::test]
async fn no_token_is_refused_and_runs_nothing() {
    let fx = fixture(Mode::Alone);
    fx.put("show.json", &states()[1].1.to_string());
    let body = json!({"action": "automatic"}).to_string();
    for (method, uri, body) in [
        ("GET", "/api/host/presence", None),
        ("GET", "/api/host/session", None),
        ("POST", "/api/host/presence", Some(body.as_str())),
    ] {
        let (status, _) = fx.call(method, uri, body, None).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{method} {uri}");
        let (status, _) = fx.call(method, uri, body, Some("not-a-token")).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{method} {uri}");
    }
    // Another site's page, holding the token, is refused too.
    let req = Request::post("/api/host/presence")
        .header("host", HOST)
        .header("origin", "https://evil.example")
        .header(header::AUTHORIZATION, format!("Bearer {HEX}"))
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.clone()))
        .unwrap();
    assert_eq!(fx.send(req).await.0, StatusCode::FORBIDDEN);
    let req = Request::post("/api/host/presence")
        .header("host", "evil.example:7838")
        .header(header::AUTHORIZATION, format!("Bearer {HEX}"))
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body))
        .unwrap();
    assert_eq!(fx.send(req).await.0, StatusCode::FORBIDDEN);
    assert!(fx.calls().is_empty(), "nothing ran: {:?}", fx.calls());
}

#[tokio::test]
async fn a_viewer_may_look_but_not_change_and_the_deny_is_audited() {
    let fx = fixture(Mode::Alone);
    fx.put("show.json", &states()[1].1.to_string());
    let (status, text) = fx
        .call("GET", "/api/host/session", None, Some("viewer-secret"))
        .await;
    assert_eq!(status, StatusCode::OK);
    let session: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(session["role"], "viewer");
    assert_eq!(session["may_change"], false);
    let (status, _) = fx
        .call("GET", "/api/host/presence", None, Some("viewer-secret"))
        .await;
    assert_eq!(status, StatusCode::OK, "a viewer may look");
    let (status, _) = fx
        .call(
            "POST",
            "/api/host/presence",
            Some(&json!({"action": "take", "release": "now", "for_secs": 3600}).to_string()),
            Some("viewer-secret"),
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let rows = fx.audit_rows();
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0]["action"], "host_presence");
    assert_eq!(rows[0]["allowed"], false);
    assert_eq!(rows[0]["actor"], "viewer");
    assert!(
        fx.calls().iter().all(|c| c[2] == "show"),
        "the CLI was never asked to change anything: {:?}",
        fx.calls()
    );
    // The store's operator may.
    let (status, text) = fx
        .call("GET", "/api/host/session", None, Some("op-secret"))
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap()["may_change"],
        true
    );
}

#[tokio::test]
async fn bad_bodies_and_durations_are_refused_before_the_cli_runs() {
    let fx = fixture(Mode::Alone);
    let huge = format!(
        "{{\"action\":\"automatic\",\"pad\":\"{}\"}}",
        "x".repeat(blut_web::host::BODY_LIMIT)
    );
    let (status, _) = fx
        .call("POST", "/api/host/presence", Some(&huge), Some(HEX))
        .await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    for (body, want) in [
        (
            json!({"action": "take", "release": "now", "for_secs": 0}),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({"action": "take", "release": "now", "for_secs": 59}),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({"action": "take", "release": "now", "for_secs": 86401}),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({"action": "give-back", "for_secs": 999999999}),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({"action": "take", "release": "now", "for_secs": "25h"}),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({"action": "take", "release": "now", "for_secs": -1}),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({"action": "take", "release": "now"}),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({"action": "take", "release": "--force", "for_secs": 60}),
            StatusCode::BAD_REQUEST,
        ),
        (json!({"action": "rm -rf /"}), StatusCode::BAD_REQUEST),
        (
            json!({"action": "automatic", "extra": 1}),
            StatusCode::BAD_REQUEST,
        ),
    ] {
        let (status, answer) = fx.change(body.clone()).await;
        assert_eq!(status, want, "{body}: {answer}");
        // The refusal names nothing the client sent.
        assert!(!answer.to_string().contains("force") && !answer.to_string().contains("rm -rf"));
    }
    let req = Request::post("/api/host/presence")
        .header("host", HOST)
        .header(header::AUTHORIZATION, format!("Bearer {HEX}"))
        .header(header::CONTENT_TYPE, "text/plain")
        .body(Body::from(json!({"action": "automatic"}).to_string()))
        .unwrap();
    assert_eq!(fx.send(req).await.0, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert!(fx.calls().is_empty(), "nothing ran: {:?}", fx.calls());
}

/// One change runs the CLI at a time: a second, while the first's CLI
/// runs, is refused busy (503) and runs nothing.
#[tokio::test]
async fn a_busy_cli_refuses_a_second_change() {
    let fx = fixture(Mode::Alone);
    fx.put("sleep", "2");
    let slow = fx.change(json!({"action": "automatic"}));
    let second = async {
        // Wait until the first change is inside the CLI.
        for _ in 0..200 {
            if !fx.calls().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        fx.change(json!({"action": "give-back", "for_secs": 3600}))
            .await
    };
    let ((first, _), (busy, text)) = tokio::join!(slow, second);
    assert_eq!(first, StatusCode::OK);
    assert_eq!(busy, StatusCode::SERVICE_UNAVAILABLE, "{text}");
    assert_eq!(fx.calls().len(), 1);
}

/// The head of a change whose body is `sent` of the `promised` bytes.
fn stalled_change(promised: usize, sent: &str) -> String {
    format!(
        "POST /api/host/presence HTTP/1.1\r\nHost: {HOST}\r\nOrigin: http://{HOST}\r\n\
         Sec-Fetch-Site: same-origin\r\nAuthorization: Bearer {HEX}\r\n\
         Content-Type: application/json\r\nContent-Length: {promised}\r\n\r\n{sent}"
    )
}

/// What a raw connection got back, within `limit`.
async fn answer_of(stream: &mut tokio::net::TcpStream, limit: Duration) -> String {
    use tokio::io::AsyncReadExt as _;
    let mut out = Vec::new();
    let _ = tokio::time::timeout(limit, stream.read_to_end(&mut out)).await;
    String::from_utf8_lossy(&out).into_owned()
}

/// A change whose body stalls holds no slot: a second change goes through
/// at once while it waits, and the stalled one is refused (408) when its
/// time is up, having run nothing.
#[tokio::test]
async fn a_stalled_body_holds_no_slot() {
    use tokio::io::AsyncWriteExt as _;
    let fx = fixture_timed(Mode::Alone, None, Some(Duration::from_secs(2)));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(blut_web::serve(listener, fx.app.clone()));
    let mut stalled = tokio::net::TcpStream::connect(addr).await.unwrap();
    stalled
        .write_all(stalled_change(64, "{\"action\":").as_bytes())
        .await
        .unwrap();
    // It is in the handler once its change is on the audit record.
    for _ in 0..300 {
        if !fx.audit_rows().is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(fx.audit_rows().len(), 1);
    let started = std::time::Instant::now();
    let (status, answer) = fx.change(json!({"action": "automatic"})).await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    assert!(
        started.elapsed() < Duration::from_secs(1),
        "it waited for the stalled body"
    );
    let text = answer_of(&mut stalled, Duration::from_secs(10)).await;
    assert!(text.starts_with("HTTP/1.1 408"), "{text}");
    assert!(started.elapsed() >= Duration::from_secs(1));
    assert_eq!(fx.calls().len(), 1, "only the whole change ran");
    server.abort();
}

/// Change bodies are read in a few intake slots, each taken before its
/// body is read: with every one held by a stalled body, another change is
/// refused busy (503) before its body, oversize here, is looked at, and
/// the stalled ones are refused (408) in time.
#[tokio::test]
async fn change_bodies_take_an_intake_slot_before_they_are_read() {
    use tokio::io::AsyncWriteExt as _;
    let fx = fixture_timed(Mode::Alone, None, Some(Duration::from_secs(2)));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(blut_web::serve(listener, fx.app.clone()));
    let mut stalled = Vec::new();
    for _ in 0..blut_web::host::CONCURRENT_INTAKE {
        let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
        s.write_all(stalled_change(64, "{").as_bytes())
            .await
            .unwrap();
        stalled.push(s);
    }
    for _ in 0..300 {
        if fx.audit_rows().len() == blut_web::host::CONCURRENT_INTAKE {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let huge = "x".repeat(blut_web::host::BODY_LIMIT * 4);
    let (busy, text) = fx
        .call("POST", "/api/host/presence", Some(&huge), Some(HEX))
        .await;
    assert_eq!(busy, StatusCode::SERVICE_UNAVAILABLE, "{text}");
    for s in &mut stalled {
        let text = answer_of(s, Duration::from_secs(10)).await;
        assert!(text.starts_with("HTTP/1.1 408"), "{text}");
    }
    assert!(fx.calls().is_empty());
    server.abort();
}

// ── the CLI's answer is untrusted ──────────────────────────────────

#[tokio::test]
async fn hostile_cli_output_is_refused_or_left_out() {
    // The typed view (the controls alone, beside a GUI other machines may
    // use): what is not a name is left out. A local view keeps it, escaped
    // (below).
    let fx = fixture_with(Mode::AloneBesideRemote, Some(Duration::from_millis(500)));
    let html = "<img src=x onerror=alert(1)>&amp;</script>";
    let mut shown = states()[2].1.clone();
    shown["why"] = json!(html);
    shown["gpu_jobs"][0]["node"] = json!(html);
    shown["trigger"] = json!({"trigger": html, "profile": "<b>game</b>"});
    fx.put("show.json", &shown.to_string());
    let (status, text) = fx.call("GET", "/api/host/presence", None, Some(HEX)).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert!(
        !text.contains('<') && !text.contains('>') && !text.contains('&'),
        "{text}"
    );
    // Free text never leaves, and a name that is not one of the closed
    // grammar does not either: the markup is in no field.
    let back: Value = serde_json::from_str(&text).unwrap();
    assert!(back.get("why").is_none(), "{back}");
    assert!(back["gpu_jobs"][0].get("node").is_none(), "{back}");
    assert!(back.get("trigger").is_none(), "{back}");
    assert_eq!(back["gpu_jobs"][0]["job"], OPEN_A, "{back}");
    assert!(back.get("next").is_none(), "an unknown field is dropped");
    // On a server only this machine reaches, the same answer keeps the
    // text, each `<`, `>` and `&` written as an escape, and still drops
    // what blut-web does not know.
    let local = fixture(Mode::Alone);
    local.put("show.json", &shown.to_string());
    let (status, text) = local
        .call("GET", "/api/host/presence", None, Some(HEX))
        .await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert!(
        !text.contains('<') && !text.contains('>') && !text.contains('&'),
        "{text}"
    );
    let back: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(back["why"], html, "{back}");
    assert_eq!(back["gpu_jobs"][0]["node"], html, "{back}");
    assert_eq!(back["trigger"]["profile"], "<b>game</b>", "{back}");
    assert!(back.get("next").is_none(), "an unknown field is dropped");

    let refused = [
        ("not json at all".to_string(), "not a JSON object"),
        ("x".repeat(2 * 1024 * 1024), "more than blut-web reads"),
        (
            json!({"schema": "blut.presence-show/v1", "configured": true,
                   "why": "y".repeat(5000)})
            .to_string(),
            "not one blut-web reads",
        ),
        (
            json!({"schema": "blut.presence-show/v1", "configured": true,
                   "gpu_jobs": [{"job": "<script>", "state": "running"}]})
            .to_string(),
            "not one blut-web reads",
        ),
        (
            json!({"schema": "evil/v1", "configured": true}).to_string(),
            "not one blut-web reads",
        ),
        (String::new(), "printed nothing"),
    ];
    for (out, why) in refused {
        fx.put("show.json", &out);
        let (status, text) = fx.call("GET", "/api/host/presence", None, Some(HEX)).await;
        assert_eq!(status, StatusCode::BAD_GATEWAY, "{why}");
        assert!(text.contains(why), "{why}: {text:.300}");
        assert!(
            !text.contains("<script>") && text.len() < 400,
            "{text:.300}"
        );
    }
    // A CLI that fails, or hangs.
    fx.put("show.json", &shown.to_string());
    fx.put("show-exit", "3");
    let (status, text) = fx.call("GET", "/api/host/presence", None, Some(HEX)).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{text}");
    std::fs::remove_file(fx.root.join("show-exit")).unwrap();
    fx.put("sleep", "5");
    let started = std::time::Instant::now();
    let (status, text) = fx.call("GET", "/api/host/presence", None, Some(HEX)).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{text}");
    assert!(text.contains("in time"), "{text}");
    assert!(started.elapsed() < Duration::from_secs(4));
    std::fs::remove_file(fx.root.join("sleep")).unwrap();
    // A change the CLI answers with something else.
    fx.put("set.json", "<html>oops</html>");
    let (status, answer) = fx
        .change(json!({"action": "give-back", "for_secs": 3600}))
        .await;
    assert_eq!(status, StatusCode::BAD_GATEWAY);
    assert!(!answer.to_string().contains("oops"));
}

// ── the export boundary ────────────────────────────────────────────

/// A job the boundary withholds is left out, uncounted: a host with one
/// clinical job and a host with two answer byte for byte the same, though
/// the host-wide count of frozen nodes (which counts withheld jobs) differs.
#[tokio::test]
async fn withheld_jobs_are_left_out_uncounted() {
    let mut answers = Vec::new();
    for clinical in [vec![CLINICAL_A], vec![CLINICAL_A, CLINICAL_B]] {
        let fx = fixture(Mode::Proxy);
        let mut jobs = vec![job(OPEN_A, "running", json!({}))];
        jobs.extend(
            clinical
                .iter()
                .map(|id| job(id, "draining", json!({"release": "now"}))),
        );
        jobs.push(job(OPEN_B, "waiting_for_gpu", json!({})));
        let mut shown = view("away", json!({}), jobs);
        shown["why"] = json!(format!("stopping {}", clinical[0]));
        shown["frozen"] = json!(clinical.len() + 1);
        fx.put("show.json", &shown.to_string());
        let (status, mut body) = fx.show().await;
        assert_eq!(status, StatusCode::OK, "{body}");
        body["now_unix_ms"] = json!(0);
        let text = body.to_string();
        for id in [CLINICAL_A, CLINICAL_B] {
            assert!(!text.contains(id), "{id} leaked: {text}");
        }
        assert!(text.contains(OPEN_A) && text.contains(OPEN_B), "{text}");
        assert!(
            !text.contains("frozen"),
            "a host-wide count is served: {text}"
        );
        answers.push(text);
    }
    assert_eq!(
        answers[0], answers[1],
        "the answer counts what it withholds"
    );
}

// ── who can reach the server (O18) ─────────────────────────────────

/// What the CLI says in the tests of a server's reach: every kind of free
/// text it prints, the host-wide count of frozen nodes, and a job the
/// boundary withholds beside one it admits.
fn everything() -> Value {
    let mut shown = states()
        .into_iter()
        .find(|(n, _)| *n == "engine-p12")
        .unwrap()
        .1;
    shown["trigger"] = json!({"trigger": "gamemode", "profile": "game",
                              "since_unix_ms": NOW - 30_000,
                              "why": "gamemoded reports a game"});
    shown["frozen"] = json!(1);
    shown["gpu_jobs"].as_array_mut().unwrap().push(job(
        CLINICAL_A,
        "draining",
        json!({"release": "now"}),
    ));
    shown
}

/// The free text of [`everything`]: why the machine counts as present, who
/// set the override and why, a profile's summary, a trigger's why, and a
/// job's release fallback as the engine words it.
const FREE_TEXT: [&str; 6] = [
    "idle 2s, unlocked",
    "brian",
    "games",
    "batch, ci: gpu 0",
    "gamemoded reports a game",
    "the command cannot drain",
];

/// The view and a change's answer of `mode`'s server for [`everything`],
/// asked with the launch token.
async fn reach(mode: Mode) -> (Value, Value) {
    reach_as(mode, HEX, &[]).await
}

/// [`reach`], asked with `bearer` (an operator's) and the headers `extra`.
async fn reach_as(mode: Mode, bearer: &str, extra: &[(&str, &str)]) -> (Value, Value) {
    let fx = fixture(mode);
    fx.put("show.json", &everything().to_string());
    let (status, text) = fx
        .call_with("GET", "/api/host/presence", None, Some(bearer), extra)
        .await;
    assert_eq!(status, StatusCode::OK, "{mode:?}: {text}");
    let shown: Value = serde_json::from_str(&text).unwrap();
    let take = json!({"action": "take", "release": "now", "for_secs": 3600}).to_string();
    let (status, text) = fx
        .call_with(
            "POST",
            "/api/host/presence",
            Some(&take),
            Some(bearer),
            extra,
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{mode:?}: {text}");
    let changed: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(changed["ok"], true, "{mode:?}: {changed}");
    assert_eq!(changed["state"], "present", "{mode:?}: {changed}");
    (shown, changed)
}

/// The typed view and a change's typed answer only: see
/// [`assert_typed_view`].
fn assert_typed(mode: Mode, shown: &Value, changed: &Value) {
    assert!(changed.get("local").is_none(), "{mode:?}: {changed}");
    assert_typed_view(mode, shown);
}

/// The typed view only: no free text, no withheld job, no mark of a local
/// view; names and fixed text where the local view has the CLI's words.
fn assert_typed_view(mode: Mode, shown: &Value) {
    let text = shown.to_string();
    assert!(shown.get("local").is_none(), "{mode:?}: {text}");
    for free in FREE_TEXT {
        assert!(!text.contains(free), "{mode:?}: {free:?} left: {text}");
    }
    assert!(!text.contains(CLINICAL_A), "{mode:?}: withheld job: {text}");
    assert!(!text.contains("frozen"), "{mode:?}: {text}");
    let jobs = shown["gpu_jobs"].as_array().unwrap();
    assert_eq!(jobs.len(), 1, "{mode:?}: {text}");
    assert_eq!(jobs[0]["job"], OPEN_A);
    assert_eq!(
        jobs[0]["release_fallback"],
        "it cannot release the GPU as asked"
    );
    assert_eq!(
        shown["trigger"],
        json!({"trigger": "gamemode", "profile": "game", "since_unix_ms": NOW - 30_000})
    );
    assert_eq!(
        shown["profiles"],
        json!([{"name": "present", "caps_gpu": true}, {"name": "away", "caps_gpu": false}])
    );
}

/// Owner decision O18: on a server no client on another machine can reach
/// (a loopback bind without `--allow-remote-gui`), the page is a local view
/// for the box owner, whether the controls are alone or with the GUI: why
/// the machine counts as present, who set the override and why, each
/// profile's summary, a trigger's why, a job's release fallback in the
/// engine's words, and every GPU job, the one the boundary withholds
/// included.
#[tokio::test]
async fn a_server_only_this_machine_reaches_shows_everything() {
    for mode in [Mode::Alone, Mode::Gui] {
        assert!(mode.local());
        let (shown, changed) = reach(mode).await;
        assert_eq!(shown["local"], true, "{mode:?}: {shown}");
        assert_eq!(changed["local"], true, "{mode:?}: {changed}");
        assert_eq!(shown["why"], "idle 2s, unlocked", "{mode:?}");
        assert_eq!(shown["override"]["by"], "brian", "{mode:?}");
        assert_eq!(shown["override"]["reason"], "games", "{mode:?}");
        assert_eq!(
            shown["profiles"][0]["summary"], "batch, ci: gpu 0",
            "{mode:?}"
        );
        assert_eq!(
            shown["trigger"]["why"], "gamemoded reports a game",
            "{mode:?}"
        );
        let jobs: Vec<&str> = shown["gpu_jobs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|j| j["job"].as_str().unwrap())
            .collect();
        assert_eq!(jobs, [OPEN_A, CLINICAL_A], "{mode:?}");
        assert_eq!(
            shown["gpu_jobs"][0]["release_fallback"], "the command cannot drain",
            "{mode:?}"
        );
        assert!(
            shown["now_unix_ms"].as_u64().unwrap() > NOW - 86_400_000 * 365,
            "blut-web's clock: {shown}"
        );
    }
}

/// The same request on a server with `--allow-remote-gui` behind a
/// loopback bind (a TLS proxy on this machine, whose remote clients arrive
/// as loopback peers) gets the typed view: the flag decides, not the bind,
/// and a request that names no proxy gets it all the same.
#[tokio::test]
async fn a_remote_gui_behind_a_loopback_bind_gets_only_the_typed_view() {
    for mode in [Mode::Proxy] {
        assert!(!mode.local());
        let (shown, changed) = reach(mode).await;
        assert_typed(mode, &shown, &changed);
    }
}

/// A bind other machines reach gets the typed view, and so do the controls
/// alone on loopback when they are served beside a GUI other machines may
/// use: the listener is the GUI's.
#[tokio::test]
async fn a_bind_other_machines_reach_gets_only_the_typed_view() {
    for mode in [Mode::Wide, Mode::AloneBesideRemote] {
        assert!(!mode.local());
        let (shown, changed) = reach(mode).await;
        assert_typed(mode, &shown, &changed);
    }
}

/// The local view is the owner's, not the whole server's: on a server only
/// this machine reaches, a store token (a principal the owner handed out)
/// gets the typed view, an operator's change answer included, and so does
/// a store token that takes the launch token's id. The guard marks the
/// launch token itself, which alone gets everything.
#[tokio::test]
async fn a_store_token_gets_only_the_typed_view_even_on_this_machine() {
    for mode in [Mode::Alone, Mode::Gui] {
        assert!(mode.local());
        let fx = fixture(mode);
        let (status, text) = fx
            .call("GET", "/api/host/session", None, Some("namesake-secret"))
            .await;
        assert_eq!(status, StatusCode::OK, "{mode:?}: {text}");
        assert_eq!(
            serde_json::from_str::<Value>(&text).unwrap()["principal"],
            blut_web::gui::security::LAUNCH_PRINCIPAL,
            "{mode:?}: the namesake has the launch token's id"
        );
        for bearer in ["op-secret", "namesake-secret"] {
            let (shown, changed) = reach_as(mode, bearer, &[]).await;
            assert!(shown.get("local").is_none(), "{mode:?} {bearer}: {shown}");
            assert_typed(mode, &shown, &changed);
        }
        // A viewer may only look, and sees the same.
        fx.put("show.json", &everything().to_string());
        let (status, text) = fx
            .call("GET", "/api/host/presence", None, Some("viewer-secret"))
            .await;
        assert_eq!(status, StatusCode::OK, "{mode:?}: {text}");
        assert_typed_view(mode, &serde_json::from_str(&text).unwrap());
        // The launch token, on the same server, gets everything.
        let (shown, changed) = reach(mode).await;
        assert_eq!(shown["local"], true, "{mode:?}: {shown}");
        assert_eq!(changed["local"], true, "{mode:?}: {changed}");
    }
}

/// A request a proxy forwarded gets the typed view, the launch token's on a
/// server only this machine reaches included: a proxy on this machine
/// hands the server clients on other machines, whatever its bind says.
/// Each header a proxy adds is enough, in any case of its name, and on a
/// server other machines may reach the headers change nothing: they only
/// take the local view away.
#[tokio::test]
async fn a_request_through_a_proxy_gets_only_the_typed_view() {
    for mode in [Mode::Alone, Mode::Gui, Mode::Proxy] {
        for (name, value) in [
            ("forwarded", "for=192.0.2.60;proto=https"),
            ("X-Forwarded-For", "192.0.2.60"),
            ("x-forwarded-host", "blut.example"),
            ("X-Forwarded-Proto", "https"),
            ("X-Real-IP", "192.0.2.60"),
            ("Via", "1.1 proxy"),
        ] {
            let (shown, changed) = reach_as(mode, HEX, &[(name, value)]).await;
            assert!(shown.get("local").is_none(), "{mode:?} {name}: {shown}");
            assert_typed(mode, &shown, &changed);
        }
    }
}

/// The page reads both answers: over the local view it shows the free text
/// and every job, and says it shows everything; over the typed view it
/// shows neither and says what it leaves out. The sentence of the typed
/// view is the one the page starts with.
#[tokio::test]
async fn the_page_shows_what_each_view_holds_and_says_which() {
    let html = blut_web::host::page::template();
    assert!(html.contains("<p id=\"scope-typed\">"), "shown at first");
    assert!(
        html.contains("<p id=\"scope-local\" hidden>"),
        "hidden at first"
    );
    for toggle in [
        "el(\"scope-local\").hidden = !m.local;",
        "el(\"scope-typed\").hidden = m.local;",
    ] {
        assert!(html.contains(toggle), "{toggle}");
    }
    let mut views = serde_json::Map::new();
    for (name, mode) in [("local", Mode::Alone), ("typed", Mode::Proxy)] {
        let fx = fixture(mode);
        views.insert(name.into(), served(&fx, &everything()).await);
    }
    let Some(models) = node(&format!(
        "const views = {};\nconst out = {{}};\n\
         for (const k of Object.keys(views)) out[k] = model(views[k]);\n\
         console.log(JSON.stringify(out));",
        Value::Object(views)
    )) else {
        return;
    };
    let local = &models["local"];
    assert_eq!(local["local"], true);
    let facts = local["facts"].to_string();
    for shown in [
        "[\"why\",\"idle 2s, unlocked\"]",
        ", set by brian: games",
        "gamemode selects game: gamemoded reports a game",
        // With no caps applied, the profile in force says its caps in words.
        "[\"caps\",\"batch, ci: gpu 0\"]",
    ] {
        assert!(facts.contains(shown), "{shown}: {facts}");
    }
    let titles: Vec<&str> = local["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|j| j["title"].as_str().unwrap())
        .collect();
    assert_eq!(
        titles,
        [
            format!("{OPEN_A} / node 0"),
            format!("{CLINICAL_A} / train")
        ]
    );
    assert!(
        local["jobs"][0]["facts"]
            .to_string()
            .contains("instead: the command cannot drain"),
        "{}",
        local["jobs"][0]["facts"]
    );

    let typed = &models["typed"];
    assert_eq!(typed["local"], false);
    let text = typed.to_string();
    for free in FREE_TEXT {
        assert!(!text.contains(free), "{free:?} shown: {text}");
    }
    assert_eq!(typed["jobs"].as_array().unwrap().len(), 1, "{text}");
}

// ── on and off ─────────────────────────────────────────────────────

#[tokio::test]
async fn the_controls_are_off_unless_asked_for() {
    let fx = fixture(Mode::Off);
    let (status, html) = fx.call("GET", "/host", None, None).await;
    assert_eq!(status, StatusCode::OK, "the page is always served");
    assert!(html.contains("Use the GPU now"));
    for (method, uri) in [
        ("GET", "/api/host/presence"),
        ("GET", "/api/host/session"),
        ("POST", "/api/host/presence"),
    ] {
        let (status, text) = fx.call(method, uri, Some("{}"), Some(HEX)).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{method} {uri}");
        assert!(text.contains("--computer"), "{text}");
    }
    assert!(fx.calls().is_empty());
}

#[tokio::test]
async fn with_the_gui_the_controls_use_its_token_and_its_cli() {
    let fx = fixture(Mode::Gui);
    fx.put("show.json", &states()[2].1.to_string());
    let (status, body) = fx.show().await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["gpu_jobs"][0]["job"], OPEN_A);
    let (status, _) = fx
        .change(json!({"action": "take", "release": "next-checkpoint", "for_secs": 3600}))
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(fx.calls().len(), 2);
    let (status, _) = fx.call("GET", "/api/host/presence", None, None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[test]
fn standalone_controls_refuse_an_address_that_is_not_loopback() {
    let state = blut_web::AppState {
        tokens: None,
        lineage_path: None,
        cli: PathBuf::from("blut"),
        audit_path: std::env::temp_dir()
            .join("host-page-refuse")
            .join("audit.jsonl"),
        triggers: Default::default(),
    };
    let why = blut_web::host::Computer::standalone(
        &state,
        "0.0.0.0:7838".parse().unwrap(),
        LaunchToken::from_hex(HEX).unwrap(),
    )
    .unwrap_err();
    assert!(why.contains("loopback"), "{why}");
}

// ── blut-web open ──────────────────────────────────────────────────

/// A port nothing listens on now.
fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

/// A blut-web process a test started, stopped however the test ends: one
/// it spawned itself (reaped), or one `blut-web open` started (by its pid).
enum Server {
    Child(std::process::Child),
    Pid(Option<u32>),
}

impl Drop for Server {
    fn drop(&mut self) {
        match self {
            Server::Child(child) => {
                let _ = child.kill();
                let _ = child.wait();
            }
            Server::Pid(Some(pid)) => {
                let _ = std::process::Command::new("kill")
                    .arg(pid.to_string())
                    .status();
            }
            Server::Pid(None) => {}
        }
    }
}

/// A home for a blut-web binary: its own XDG dirs, a fake CLI, and the
/// test binary's stores.
struct OpenHome {
    _dir: tempfile::TempDir,
    root: PathBuf,
    bind: String,
}

impl OpenHome {
    fn new() -> Self {
        stores();
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::hard_link(fake_cli(), root.join("blut")).unwrap();
        std::fs::write(root.join("show.json"), states()[2].1.to_string()).unwrap();
        let bind = format!("127.0.0.1:{}", free_port());
        Self {
            _dir: dir,
            root,
            bind,
        }
    }

    fn command(&self, args: &[&str]) -> std::process::Command {
        let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_blut-web"));
        cmd.args(args)
            .arg("--bind")
            .arg(&self.bind)
            .arg("--cli")
            .arg(self.root.join("blut"))
            .arg("--audit")
            .arg(self.root.join("state/audit.jsonl"))
            .env("XDG_STATE_HOME", self.root.join("xdg-state"))
            .env("XDG_CONFIG_HOME", self.root.join("xdg-config"))
            .env("XDG_DATA_HOME", self.root.join("xdg-data"))
            .env("HOME", self.root.join("home"))
            .env("RUST_LOG", "warn");
        cmd
    }

    fn open(&self) -> std::process::Output {
        self.command(&["open", "--print-url", "--wait", "30"])
            .output()
            .unwrap()
    }

    /// A GET on the server, with `bearer` when given: its status and text.
    fn get(&self, path: &str, bearer: Option<&str>) -> (u16, String) {
        use std::io::{Read as _, Write as _};
        let mut s = std::net::TcpStream::connect(&self.bind).unwrap();
        let auth = bearer
            .map(|t| format!("Authorization: Bearer {t}\r\n"))
            .unwrap_or_default();
        write!(
            s,
            "GET {path} HTTP/1.1\r\nHost: {}\r\n{auth}Connection: close\r\n\r\n",
            self.bind
        )
        .unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        (out[9..12].parse().unwrap(), out)
    }

    /// The token of `url`, a Computer page URL for this home's server.
    fn token_of(&self, url: &str) -> String {
        let prefix = format!("http://{}/host#token=", self.bind);
        let token = url.strip_prefix(&prefix).unwrap_or_else(|| panic!("{url}"));
        assert_eq!(token.len(), 64, "{url}");
        token.to_string()
    }
}

#[test]
fn open_starts_blut_web_and_prints_a_url_its_token_works_for() {
    let home = OpenHome::new();
    let first = home.open();
    let stderr = String::from_utf8_lossy(&first.stderr).into_owned();
    let pid = stderr
        .split("(pid ")
        .nth(1)
        .and_then(|rest| rest.split(')').next())
        .and_then(|pid| pid.parse::<u32>().ok());
    let _server = Server::Pid(pid);
    assert!(first.status.success(), "{stderr}");
    assert!(pid.is_some(), "it says what it started: {stderr}");
    let url = String::from_utf8(first.stdout).unwrap().trim().to_string();
    let token = home.token_of(&url);
    // The URL file is private.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let port = home.bind.rsplit(':').next().unwrap();
        let file = home.root.join(format!("state/web-gui/computer-{port}.url"));
        let mode = std::fs::metadata(&file).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }
    // The token works on the server it started, and the page reads presence
    // through the fake CLI.
    assert_eq!(home.get("/api/host/session", Some(&token)).0, 200);
    assert_eq!(home.get("/api/host/session", None).0, 401);
    let (status, body) = home.get("/api/host/presence", Some(&token));
    assert_eq!(status, 200, "{body}");
    assert!(body.contains(OPEN_A), "{body}");
    // A second open finds it running and starts nothing.
    let second = home.open();
    let stderr = String::from_utf8_lossy(&second.stderr).into_owned();
    assert!(second.status.success(), "{stderr}");
    assert!(!stderr.contains("started blut-web"), "{stderr}");
    assert_eq!(String::from_utf8(second.stdout).unwrap().trim(), url);
}

/// With the editor on (`--workspace`), `open` takes the editor's launch
/// URL: one token opens both pages.
#[test]
fn open_uses_the_editors_token_when_the_gui_serves() {
    let home = OpenHome::new();
    let workspace = home.root.join("ws");
    std::fs::create_dir_all(&workspace).unwrap();
    let log = std::fs::File::create(home.root.join("server.log")).unwrap();
    let mut serve = home.command(&["--workspace", workspace.to_str().unwrap()]);
    serve
        .stdin(std::process::Stdio::null())
        .stdout(log.try_clone().unwrap())
        .stderr(log);
    let _server = Server::Child(serve.spawn().unwrap());
    let port = home.bind.rsplit(':').next().unwrap();
    let gui_url = home.root.join(format!("state/web-gui/gui-{port}.url"));
    let deadline = std::time::Instant::now() + Duration::from_secs(60);
    while !std::fs::read_to_string(&gui_url).is_ok_and(|t| t.ends_with('\n')) {
        assert!(
            std::time::Instant::now() < deadline,
            "the GUI never wrote its URL: {}",
            std::fs::read_to_string(home.root.join("server.log")).unwrap_or_default()
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    let out = home.open();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "{stderr}");
    assert!(!stderr.contains("started blut-web"), "{stderr}");
    let url = String::from_utf8(out.stdout).unwrap().trim().to_string();
    let token = home.token_of(&url);
    let gui_token = std::fs::read_to_string(&gui_url).unwrap();
    assert!(gui_token.trim().ends_with(&format!("/plan#token={token}")));
    assert_eq!(home.get("/api/host/session", Some(&token)).0, 200);
    assert!(
        !home
            .root
            .join(format!("state/web-gui/computer-{port}.url"))
            .exists(),
        "one launch URL file per server"
    );
}

/// The launch token is on no command line: `xdg-open` gets a private page
/// (0600, in the 0700 state directory) that sends the browser on, and the
/// server `open` starts gets none either.
#[test]
fn open_keeps_the_token_out_of_every_command_line() {
    let home = OpenHome::new();
    let bin = home.root.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    std::fs::hard_link(fake_cli(), bin.join("xdg-open")).unwrap();
    let path = format!(
        "{}:{}",
        bin.display(),
        std::env::var("PATH").unwrap_or_default()
    );
    let out = home
        .command(&["open", "--wait", "30"])
        .env("PATH", path)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    let pid = stderr
        .split("(pid ")
        .nth(1)
        .and_then(|rest| rest.split(')').next())
        .and_then(|pid| pid.parse::<u32>().ok());
    let _server = Server::Pid(pid);
    assert!(out.status.success(), "{stderr}");
    let port = home.bind.rsplit(':').next().unwrap();
    let dir = home.root.join("state/web-gui");
    let url = std::fs::read_to_string(dir.join(format!("computer-{port}.url"))).unwrap();
    let token = home.token_of(url.trim());
    let args = std::fs::read_to_string(bin.join("xdg-open.args")).unwrap();
    assert!(
        !args.contains(&token),
        "xdg-open's command line has the token: {args}"
    );
    #[cfg(target_os = "linux")]
    {
        let cmdline = std::fs::read(format!("/proc/{}/cmdline", pid.unwrap())).unwrap();
        assert!(
            !String::from_utf8_lossy(&cmdline).contains(&token),
            "the server's command line has the token"
        );
    }
    assert!(!String::from_utf8_lossy(&out.stdout).contains(&token));
    assert!(!stderr.contains(&token));
    // What xdg-open got: a private page that sends the browser to the URL.
    let page = PathBuf::from(args.trim());
    assert_eq!(page.parent().unwrap(), dir.as_path(), "{args}");
    let html = std::fs::read_to_string(&page).unwrap();
    assert!(html.contains(&format!("url={}", url.trim())), "{html}");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&page), 0o600);
        assert_eq!(mode(&dir), 0o700);
    }
}

#[test]
fn open_refuses_an_address_that_is_not_loopback() {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_blut-web"))
        .args(["open", "--print-url", "--bind", "0.0.0.0:7838"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("loopback"));
}

/// Something other than blut-web on the address: `open` starts nothing and
/// says so.
#[test]
fn open_refuses_an_address_another_program_holds() {
    let home = OpenHome::new();
    let listener = std::net::TcpListener::bind(&home.bind).unwrap();
    let answer = std::thread::spawn(move || {
        use std::io::{Read as _, Write as _};
        if let Ok((mut s, _)) = listener.accept() {
            let mut buf = [0u8; 1024];
            let _ = s.read(&mut buf);
            let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nhi");
        }
    });
    let out = home.open();
    answer.join().unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{stderr}");
    assert!(stderr.contains("something other than blut-web"), "{stderr}");
    assert!(!stderr.contains("started blut-web"), "{stderr}");
}

/// The Computer page alone serves this machine only: blut-web refuses
/// `--allow-remote-gui` without `--workspace`, `--computer
/// --allow-remote-gui` as typed included, and says why, rather than serve
/// the page behind a guard a proxy on this machine would get round.
#[test]
fn the_computer_page_alone_refuses_allow_remote_gui() {
    use std::io::Read as _;
    let home = OpenHome::new();
    for args in [
        &["--computer", "--allow-remote-gui"][..],
        &["--allow-remote-gui"],
    ] {
        let child = home
            .command(args)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let mut server = Server::Child(child);
        let Server::Child(child) = &mut server else {
            unreachable!()
        };
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        let status = loop {
            if let Some(status) = child.try_wait().unwrap() {
                break status;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "{args:?}: blut-web started instead of refusing"
            );
            std::thread::sleep(Duration::from_millis(50));
        };
        let mut stderr = String::new();
        child
            .stderr
            .take()
            .unwrap()
            .read_to_string(&mut stderr)
            .unwrap();
        assert!(!status.success(), "{args:?}: {stderr}");
        assert!(
            stderr.contains("refusing --allow-remote-gui without --workspace"),
            "{args:?}: {stderr}"
        );
        assert!(stderr.contains("this machine only"), "{args:?}: {stderr}");
    }
}

// ── outside jobs ───────────────────────────────────────────────────

/// The slot wrappers' outside jobs are the owner's local view: the launch
/// token on a server only this machine reaches gets them whole; a store
/// token, a proxied request, a server other machines reach and the typed
/// queue get the one fixed refusal or nothing of them (never exported).
#[tokio::test]
async fn outside_jobs_are_shown_to_the_owner_only_and_never_leave() {
    for mode in [Mode::Alone, Mode::Gui] {
        let fx = fixture(mode);
        let (status, text) = fx.call("GET", "/api/host/outside", None, Some(HEX)).await;
        assert_eq!(status, StatusCode::OK, "{mode:?}: {text}");
        let body: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(body["local"], true, "{body}");
        assert_eq!(body["schema"], "blut.outside-jobs/v1", "{body}");
        let job = &body["jobs"][0];
        assert_eq!(job["state"], "waiting", "{body}");
        assert_eq!(job["pool"], "oneoff", "{body}");
        assert!(
            job["command"].as_str().unwrap().contains(OUTSIDE_SECRET),
            "{body}"
        );
    }
    let refused = |mode: Mode, status: StatusCode, text: &str| {
        assert_eq!(status, StatusCode::NOT_FOUND, "{mode:?}: {text}");
        assert!(!text.contains(OUTSIDE_SECRET), "{mode:?}: {text}");
        assert!(!text.contains("oneoff"), "{mode:?}: {text}");
    };
    for mode in [Mode::Alone, Mode::Gui] {
        let fx = fixture(mode);
        // A store token, whatever its role or id.
        for bearer in ["viewer-secret", "op-secret", "namesake-secret"] {
            let (status, text) = fx
                .call("GET", "/api/host/outside", None, Some(bearer))
                .await;
            refused(mode, status, &text);
            assert!(text.contains("local view"), "{text}");
        }
        // The launch token through a proxy.
        let (status, text) = fx
            .call_with(
                "GET",
                "/api/host/outside",
                None,
                Some(HEX),
                &[("x-forwarded-for", "203.0.113.9")],
            )
            .await;
        refused(mode, status, &text);
    }
    // A server other machines may reach: the launch token too.
    for mode in [Mode::Proxy, Mode::Wide, Mode::AloneBesideRemote] {
        let fx = fixture(mode);
        for bearer in [HEX, "op-secret"] {
            let (status, text) = fx
                .call("GET", "/api/host/outside", None, Some(bearer))
                .await;
            refused(mode, status, &text);
        }
    }
    // The controls off: the route is off.
    let fx = fixture(Mode::Off);
    let (status, text) = fx.call("GET", "/api/host/outside", None, Some(HEX)).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{text}");
    assert!(!text.contains(OUTSIDE_SECRET), "{text}");
    // The typed queue (an export) names no outside job, to any token.
    for mode in [Mode::Alone, Mode::Proxy] {
        let fx = fixture(mode);
        for uri in [
            "/api/queue",
            "/api/queue?all=true",
            "/api/queue?format=text",
        ] {
            for bearer in ["viewer-secret", "op-secret"] {
                let (status, text) = fx.call("GET", uri, None, Some(bearer)).await;
                assert!(
                    !text.contains(OUTSIDE_SECRET),
                    "{mode:?} {uri} {status}: {text}"
                );
                assert!(
                    !text.contains("outside-1"),
                    "{mode:?} {uri} {status}: {text}"
                );
            }
        }
    }
}

/// The page's rows of the outside jobs, under node.
#[test]
fn the_page_lists_outside_jobs_from_the_local_view() {
    let list = json!({
        "schema": "blut.outside-jobs/v1",
        "generated_unix_ms": NOW,
        "jobs": [
            {"id": "a", "pool": "oneoff", "state": "waiting", "pid": 1,
             "command": "cargo test -p x", "cwd": "/w", "session": "blut/feat",
             "queued_unix_ms": NOW - 125_000},
            {"id": "b", "pool": "wd", "state": "ended", "pid": 2, "exit_code": 101,
             "command": "cargo build", "queued_unix_ms": NOW - 600_000,
             "started_unix_ms": NOW - 540_000, "ended_unix_ms": NOW - 60_000}
        ]
    });
    let Some(rows) = node(&format!(
        "console.log(JSON.stringify([outsideRows({list}), outsideRows(null), outsideRows({{}})]));"
    )) else {
        return;
    };
    assert_eq!(
        rows[0],
        json!([
            [
                "oneoff",
                "waiting",
                "2 min",
                "-",
                "blut/feat",
                "cargo test -p x"
            ],
            [
                "wd",
                "ended (exit 101)",
                "1 min",
                "8 min",
                "-",
                "cargo build"
            ]
        ])
    );
    assert_eq!(rows[1], json!([]));
    assert_eq!(rows[2], json!([]));
    // The page asks for them only in the owner's local view.
    let page = blut_web::host::page::template();
    assert!(page.contains("if (!local) { section.hidden = true; return; }"));
}

/// The rule in force (docs/PARTICIPATION.md P16) leaves as words and the
/// window's name; its why is free text and only the local view has it; a
/// rule the page does not know is left out.
#[tokio::test]
async fn the_rule_in_force_leaves_as_words_and_its_why_only_locally() {
    let mut shown = states()[2].1.clone();
    shown["rule"] = json!({
        "by": "window", "why": "window work (mon 09:00-17:00): the desktop first",
        "mode": "auto", "mode_source": "broker.toml", "paused": true, "window": "work"
    });
    let fx = fixture_with(Mode::AloneBesideRemote, Some(Duration::from_millis(500)));
    let back = served(&fx, &shown).await;
    assert_eq!(
        back["rule"],
        json!({"by": "window", "mode": "auto", "mode_source": "broker.toml",
               "paused": true, "window": "work"}),
        "{back}"
    );
    let local = fixture(Mode::Alone);
    local.put("show.json", &shown.to_string());
    let (status, text) = local
        .call("GET", "/api/host/presence", None, Some(HEX))
        .await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let back: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(
        back["rule"]["why"], "window work (mon 09:00-17:00): the desktop first",
        "{back}"
    );
    shown["rule"]["by"] = json!("magic");
    shown["rule"]["window"] = json!("a window/with a path");
    let back = served(&fx, &shown).await;
    assert!(back.get("rule").is_none(), "{back}");
}
