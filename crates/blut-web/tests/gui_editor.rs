// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The plan editor over HTTP (package gui-editor, docs/GUI.md §3 and §6).
//!
//! Every request goes through the real router and guard, as the page sends
//! it. The CLI and `blut-dsl` are fakes: shell scripts that record their
//! argv and a copy of the file they were handed, and print a recorded
//! answer. No cookbook, no GPU and no real run is involved.
//!
//! The fixture plans in tests/goldens/gui_plan_*.json set every node knob,
//! expansions (with templates) and condition gates; they are written in the
//! editor's canonical form, which must be a fixpoint. tests/goldens/
//! gui_layout.json is the layout of tests/goldens/gui_layout_plan.json
//! (`regenerate_layout_golden` rewrites it, for an intended change only).

use std::path::{Path, PathBuf};

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use blut_web::gui::security::LaunchToken;
use blut_web::gui::{GuiConfig, GuiState};
use serde_json::{Value, json};
use tower::util::ServiceExt;

const HEX: &str = "0f1e2d3c4b5a69788796a5b4c3d2e1f00f1e2d3c4b5a69788796a5b4c3d2e1f0";
const HOST: &str = "127.0.0.1:7838";
const VIEWER: &str = "viewer-secret";
const OPERATOR: &str = "operator-secret";
const LAYOUT_GOLDEN: &str = "tests/goldens/gui_layout.json";

fn golden(name: &str) -> String {
    std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/goldens")
            .join(name),
    )
    .unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// The fixture plans that must be canonical fixpoints.
const FIXTURES: &[&str] = &[
    "gui_plan_knobs.json",
    "gui_plan_graph.json",
    "gui_layout_plan.json",
];

/// A workspace, a state dir beside it, and fake tools.
struct Fx {
    dir: tempfile::TempDir,
    ws: PathBuf,
    audit: PathBuf,
    cli: PathBuf,
    dsl: PathBuf,
    store: bool,
}

impl Fx {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let ws = dir.path().join("ws");
        std::fs::create_dir_all(ws.join("plans")).unwrap();
        let tools = dir.path().join("tools");
        std::fs::create_dir_all(&tools).unwrap();
        let audit = dir.path().join("state").join("audit.jsonl");
        let fx = Self {
            cli: tools.join("fake-blut"),
            dsl: tools.join("fake-blut-dsl"),
            dir,
            ws,
            audit,
            store: false,
        };
        fx.fake_tools(&json!({"accepted": true}), 0);
        fx
    }

    fn with_store(mut self) -> Self {
        self.store = true;
        self
    }

    fn tools(&self) -> PathBuf {
        self.dir.path().join("tools")
    }

    /// (Re)write the fake CLI and `blut-dsl`. The CLI's `plan check` prints
    /// `verdict` and exits `code`; its `catalog export` prints a one-stage
    /// catalog. The dsl prints a plan, or refuses a script holding `fail`.
    fn fake_tools(&self, verdict: &Value, code: i32) {
        let t = self.tools();
        std::fs::write(t.join("verdict.json"), verdict.to_string()).unwrap();
        std::fs::write(
            t.join("catalog.json"),
            json!({"schema": "blut.catalog/v1", "manifest_version": 1, "stages": [
                {"name": "demo.make", "input_kind": "unit", "output_kind": "demo.a", "args_schema": {}}
            ], "recipes": []})
            .to_string(),
        )
        .unwrap();
        let d = t.display();
        let cli = format!(
            "#!/bin/sh\n\
             case \"$1\" in\n\
             plan)\n\
               printf '%s\\n' \"$@\" > '{d}/check-argv'\n\
               cp \"$3\" '{d}/check-seen'\n\
               cat '{d}/verdict.json'\n\
               echo 'a note on stderr' >&2\n\
               exit {code} ;;\n\
             catalog)\n\
               printf '%s\\n' \"$@\" > '{d}/catalog-argv'\n\
               cat '{d}/catalog.json' ;;\n\
             *) exit 2 ;;\n\
             esac\n"
        );
        let dsl = format!(
            "#!/bin/sh\n\
             printf '%s\\n' \"$@\" > '{d}/dsl-argv'\n\
             if grep -q fail \"$1\"; then echo \"error: $1:1: no build\" >&2; exit 1; fi\n\
             printf '%s' '{{\"name\":\"from-star\",\"nodes\":[{{\"stage\":\"demo.make\",\"args\":{{\"n\":18446744073709551615}}}}],\"edges\":[]}}'\n"
        );
        for (path, text) in [(&self.cli, cli), (&self.dsl, dsl)] {
            std::fs::write(path, text).unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
            }
        }
    }

    fn state_dir(&self) -> PathBuf {
        self.audit.parent().unwrap().join("web-gui")
    }

    fn app(&self) -> axum::Router {
        self.app_with_capacity().0
    }

    /// The app, and its editor's slots, which a test can take to fill.
    fn app_with_capacity(&self) -> (axum::Router, blut_web::gui::editor::slots::Capacity) {
        self.app_with(|_| {})
    }

    /// [`Fx::app_with_capacity`], with the GUI changed by `tune` first.
    fn app_with(
        &self,
        tune: impl FnOnce(&mut GuiState),
    ) -> (axum::Router, blut_web::gui::editor::slots::Capacity) {
        let tokens = self.store.then(|| {
            std::sync::Arc::new(
                blut::rbac::TokenStore::parse(&format!(
                    "[[token]]\nid=\"viewer-1\"\nhash=\"{}\"\nrole=\"viewer\"\ntenant=\"default\"\n\
                     [[token]]\nid=\"operator-1\"\nhash=\"{}\"\nrole=\"operator\"\ntenant=\"default\"\n",
                    blut::rbac::hash_token(VIEWER),
                    blut::rbac::hash_token(OPERATOR),
                ))
                .unwrap(),
            )
        });
        let state = blut_web::AppState {
            tokens,
            lineage_path: None,
            cli: self.cli.clone(),
            audit_path: self.audit.clone(),
            triggers: Default::default(),
        };
        let mut gui = GuiState::new(
            &state,
            GuiConfig {
                workspace: self.ws.clone(),
                bind: HOST.parse().unwrap(),
                allow_remote: false,
                public_origin: None,
                dsl: self.dsl.clone(),
            },
            LaunchToken::from_hex(HEX).unwrap(),
        )
        .unwrap();
        tune(&mut gui);
        let capacity = gui.editor.clone();
        (blut_web::build_app(state, Some(gui)), capacity)
    }

    fn put_file(&self, rel: &str, bytes: &[u8]) -> PathBuf {
        let path = self.ws.join(rel);
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn audit_rows(&self) -> Vec<Value> {
        std::fs::read_to_string(&self.audit)
            .unwrap_or_default()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }
}

/// Percent-encode a query value.
fn enc(s: &str) -> String {
    s.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                char::from(b).to_string()
            }
            _ => format!("%{b:02X}"),
        })
        .collect()
}

/// Send a request as the page does: this server's host and origin, and
/// `bearer` (the launch token when `None`).
async fn send(
    app: axum::Router,
    method: &str,
    uri: &str,
    body: Option<String>,
    bearer: Option<&str>,
) -> (StatusCode, Value) {
    let (status, _, value) = send_sized(app, method, uri, body, bearer).await;
    (status, value)
}

/// [`send`], with the size of the answer's body in bytes.
async fn send_sized(
    app: axum::Router,
    method: &str,
    uri: &str,
    body: Option<String>,
    bearer: Option<&str>,
) -> (StatusCode, usize, Value) {
    let auth = format!("Bearer {}", bearer.unwrap_or(HEX));
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header("host", HOST)
        .header("origin", "http://127.0.0.1:7838")
        .header("sec-fetch-site", "same-origin")
        .header(header::AUTHORIZATION, auth);
    let req = match body {
        Some(b) => req
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(b)),
        None => req.body(Body::empty()),
    }
    .unwrap();
    let res = app.oneshot(req).await.unwrap();
    let status = res.status();
    let bytes = axum::body::to_bytes(res.into_body(), 64 << 20)
        .await
        .unwrap();
    (
        status,
        bytes.len(),
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

async fn open(fx: &Fx, rel: &str) -> (StatusCode, Value) {
    send(
        fx.app(),
        "GET",
        &format!("/api/plan/file?path={}", enc(rel)),
        None,
        None,
    )
    .await
}

async fn save(
    fx: &Fx,
    rel: &str,
    text: &str,
    base: Option<&str>,
    bearer: Option<&str>,
) -> (StatusCode, Value) {
    let mut body = json!({"path": rel, "text": text});
    if let Some(base) = base {
        body["base_sha256"] = json!(base);
    }
    send(
        fx.app(),
        "PUT",
        "/api/plan/file",
        Some(body.to_string()),
        bearer,
    )
    .await
}

async fn apply(fx: &Fx, text: &str, ops: Value) -> (StatusCode, Value) {
    send(
        fx.app(),
        "POST",
        "/api/plan/apply",
        Some(json!({"text": text, "ops": ops}).to_string()),
        None,
    )
    .await
}

/// What identifies a file's bytes on disk beyond them: a rewrite changes
/// the inode (rename over) or the modification time.
fn stamp(path: &Path) -> (u64, std::time::SystemTime) {
    let meta = std::fs::metadata(path).unwrap();
    #[cfg(unix)]
    let ino = std::os::unix::fs::MetadataExt::ino(&meta);
    #[cfg(not(unix))]
    let ino = 0;
    (ino, meta.modified().unwrap())
}

#[tokio::test]
async fn open_then_save_unchanged_writes_nothing_for_canonical_and_hand_written_files() {
    let fx = Fx::new();
    let canonical = golden("gui_plan_knobs.json");
    // Written by hand: keys out of order, tabs, no trailing newline.
    let hand = "{ \"version\": 1, \"edges\": [[0,1]],\n\t\"nodes\": [ {\"args\": {\"b\": 2, \"a\": 1.0}, \"stage\": \"x\"},\n\t{\"stage\": \"y\"} ],\n\"name\": \"hand\" }";
    for (rel, bytes, is_canonical) in [
        ("plans/canonical.json", canonical.as_str(), true),
        ("plans/hand.json", hand, false),
    ] {
        let path = fx.put_file(rel, bytes.as_bytes());
        let before = stamp(&path);
        std::thread::sleep(std::time::Duration::from_millis(20));

        let (status, opened) = open(&fx, rel).await;
        assert_eq!(status, StatusCode::OK, "{opened}");
        assert_eq!(opened["text"], bytes);
        assert_eq!(opened["kind"], "plan_spec");
        assert_eq!(opened["writable"], true);
        assert_eq!(opened["canonical"], is_canonical, "{rel}");
        assert_eq!(opened["diagnostics"], json!([]), "{rel}");
        let sha = opened["version"]["sha256"].as_str().unwrap().to_string();

        // The raw view saves the bytes it holds: nothing is written.
        let (status, saved) =
            save(&fx, rel, opened["text"].as_str().unwrap(), Some(&sha), None).await;
        assert_eq!(status, StatusCode::OK, "{saved}");
        assert_eq!(saved["written"], false, "{rel}");
        assert_eq!(saved["version"]["sha256"], sha.as_str());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), bytes);
        assert_eq!(stamp(&path), before, "{rel} was rewritten");

        // The graph view saves canonical text. For a canonical file that is
        // its own bytes, so nothing is written either; a hand-written file
        // would be reformatted, which the page says before it happens.
        let (status, parsed) = apply(&fx, bytes, json!([])).await;
        assert_eq!(status, StatusCode::OK, "{parsed}");
        assert_eq!(parsed["canonical"], is_canonical);
        if is_canonical {
            assert_eq!(parsed["text"], bytes);
            let (_, saved) =
                save(&fx, rel, parsed["text"].as_str().unwrap(), Some(&sha), None).await;
            assert_eq!(saved["written"], false);
            assert_eq!(stamp(&path), before);
        } else {
            assert_ne!(parsed["text"], bytes);
            assert_eq!(
                blut_web::gui::types::is_canonical(parsed["text"].as_str().unwrap()),
                Some(true)
            );
        }
    }
}

#[tokio::test]
async fn fixture_plans_are_canonical_fixpoints() {
    let fx = Fx::new();
    for name in FIXTURES {
        let text = golden(name);
        assert_eq!(
            blut_web::gui::types::is_canonical(&text),
            Some(true),
            "{name} is not in canonical form"
        );
        let rel = format!("plans/{name}");
        fx.put_file(&rel, text.as_bytes());
        let (status, opened) = open(&fx, &rel).await;
        assert_eq!(status, StatusCode::OK, "{opened}");
        assert_eq!(opened["canonical"], true, "{name}");
        assert_eq!(opened["diagnostics"], json!([]), "{name}");
        // parse -> render gives the same bytes.
        let (status, parsed) = apply(&fx, &text, json!([])).await;
        assert_eq!(status, StatusCode::OK, "{parsed}");
        assert_eq!(parsed["text"].as_str().unwrap(), text, "{name} moved");
    }
    // The every-knob plan sets every knob, and an integer past 2^53 and a
    // float with a zero fraction keep their exact text for the node panel.
    let (_, opened) = open(&fx, "plans/gui_plan_knobs.json").await;
    let node = &opened["plan"]["spec"]["nodes"][0];
    for knob in [
        "retry", "timeout", "priority", "pure", "needs", "launch", "cache",
    ] {
        assert!(!node[knob].is_null(), "the fixture sets {knob}");
    }
    let args = opened["plan"]["node_args"][0].as_str().unwrap();
    assert!(args.contains("\"seed\": 18446744073709551615"), "{args}");
    assert!(args.contains("\"ratio\": 1.0"), "{args}");
    // And the graph plan has expansions (a template with an edge) and gates.
    let (_, opened) = open(&fx, "plans/gui_plan_graph.json").await;
    assert_eq!(
        opened["plan"]["spec"]["expansions"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        opened["plan"]["spec"]["condition_gates"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
}

#[tokio::test]
async fn remove_node_renumbers_edges_and_gates() {
    let fx = Fx::new();
    let text = golden("gui_plan_graph.json");
    // Node 2 (demo.train) is fed by 0, feeds 4, and gate 0 targets it.
    let (status, edited) = apply(&fx, &text, json!([{"op": "remove_node", "index": 2}])).await;
    assert_eq!(status, StatusCode::OK, "{edited}");
    let spec = &edited["plan"]["spec"];
    let stages: Vec<&str> = spec["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n["stage"].as_str().unwrap())
        .collect();
    assert_eq!(
        stages,
        ["demo.load", "demo.decide", "demo.skip", "demo.merge"]
    );
    assert_eq!(spec["edges"], json!([[0, 1], [0, 2], [2, 3]]));
    assert_eq!(
        spec["condition_gates"],
        json!([{"condition": 1, "target": 2, "when": false}])
    );
    let parents: Vec<&Value> = spec["expansions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| &m["parent"])
        .collect();
    assert_eq!(parents, [&json!(0), &json!(3)]);
    let removed: Vec<&str> = edited["notes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d["field"].as_str().unwrap())
        .collect();
    assert_eq!(removed, ["edges[1]", "edges[3]", "condition_gates[0]"]);
    assert_eq!(edited["diagnostics"], json!([]));
    assert_eq!(
        blut_web::gui::types::is_canonical(edited["text"].as_str().unwrap()),
        Some(true)
    );
}

#[tokio::test]
async fn removing_an_expansion_parent_is_refused() {
    let fx = Fx::new();
    let text = golden("gui_plan_graph.json");
    let (status, why) = apply(&fx, &text, json!([{"op": "remove_node", "index": 0}])).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{why}");
    let d = &why["diagnostics"][0];
    assert_eq!(d["severity"], "error");
    assert_eq!(d["node"], 0);
    assert_eq!(d["field"], "expansions[0].parent");
    assert!(d["message"].as_str().unwrap().contains("'fan'"), "{d}");
    // A later edit in the same list is not applied either.
    let (status, _) = apply(
        &fx,
        &text,
        json!([{"op": "set_name", "name": "x"}, {"op": "remove_node", "index": 4}]),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn move_edge_keeps_the_tuple_order_through_a_save() {
    let fx = Fx::new();
    let merge = json!({"name": "merge", "nodes": [
        {"stage": "a"}, {"stage": "b"}, {"stage": "c"}, {"stage": "join"}
    ], "edges": [[0, 3], [1, 3], [2, 3]]})
    .to_string();
    let (status, edited) = apply(
        &fx,
        &merge,
        json!([{"op": "move_edge", "index": 2, "position": 0}]),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{edited}");
    assert_eq!(
        edited["plan"]["spec"]["edges"],
        json!([[2, 3], [0, 3], [1, 3]])
    );
    // Saved and reopened, the order is the same.
    let text = edited["text"].as_str().unwrap();
    let (status, saved) = save(&fx, "plans/merge.json", text, None, None).await;
    assert_eq!(status, StatusCode::OK, "{saved}");
    assert_eq!(saved["written"], true);
    assert_eq!(saved["canonical"], true);
    let (_, opened) = open(&fx, "plans/merge.json").await;
    assert_eq!(
        opened["plan"]["spec"]["edges"],
        json!([[2, 3], [0, 3], [1, 3]])
    );
    assert_eq!(opened["canonical"], true);

    // Unknown operations and fields are refused, not ignored.
    for ops in [
        json!([{"op": "teleport"}]),
        json!([{"op": "move_edge", "index": 0, "position": 1, "and": 2}]),
        json!([{"op": "add_node", "node": {"stage": "x", "colour": "red"}}]),
    ] {
        let (status, _) = apply(&fx, &merge, ops.clone()).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{ops}");
    }
}

#[tokio::test]
async fn a_stale_version_gives_409_and_the_file_is_untouched() {
    let fx = Fx::new();
    let path = fx.put_file("plans/p.json", b"{\"name\":\"p\",\"nodes\":[]}\n");
    let (_, opened) = open(&fx, "plans/p.json").await;
    let sha = opened["version"]["sha256"].as_str().unwrap().to_string();
    // Someone else changes the file.
    std::fs::write(&path, b"{\"name\":\"theirs\",\"nodes\":[]}\n").unwrap();
    let (status, why) = save(
        &fx,
        "plans/p.json",
        "{\"name\":\"mine\",\"nodes\":[]}",
        Some(&sha),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{why}");
    assert!(
        why["error"]
            .as_str()
            .unwrap()
            .contains("changed since it was read"),
        "{why}"
    );
    assert_eq!(
        std::fs::read(&path).unwrap(),
        b"{\"name\":\"theirs\",\"nodes\":[]}\n"
    );
    // Creating over an existing file is stale too.
    let (status, _) = save(&fx, "plans/p.json", "{}", None, None).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(
        std::fs::read(&path).unwrap(),
        b"{\"name\":\"theirs\",\"nodes\":[]}\n"
    );
}

#[tokio::test]
async fn save_takes_any_json_and_refuses_text_that_is_not() {
    let fx = Fx::new();
    // A plan still being written: JSON, not yet a PlanSpec.
    let (status, saved) = save(&fx, "plans/wip.json", "{\"name\": \"wip\"}", None, None).await;
    assert_eq!(status, StatusCode::OK, "{saved}");
    assert_eq!(saved["written"], true);
    assert!(!saved["diagnostics"].as_array().unwrap().is_empty());
    let (status, why) = save(&fx, "plans/bad.json", "{\"name\": ", None, None).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{why}");
    assert!(!fx.ws.join("plans/bad.json").exists());
    // `.star` is read-only.
    let (status, _) = save(&fx, "plans/s.star", "{}", None, None).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(!fx.ws.join("plans/s.star").exists());
}

#[tokio::test]
async fn a_file_near_the_limit_can_be_saved_back() {
    // JSON-escaping a file full of quotes nearly doubles it, past axum's
    // default 2 MiB body limit; the editor's own limit allows for that.
    let fx = Fx::new();
    let quotes = "\\\"".repeat(700_000);
    let text =
        format!("{{\"name\":\"big\",\"nodes\":[{{\"stage\":\"s\",\"args\":\"{quotes}\"}}]}}");
    assert!(text.len() < blut_web::gui::types::MAX_FILE_BYTES);
    assert!(json!({"text": text}).to_string().len() > 2 * 1024 * 1024);
    fx.put_file("plans/big.json", text.as_bytes());
    let (status, opened) = open(&fx, "plans/big.json").await;
    assert_eq!(status, StatusCode::OK);
    let sha = opened["version"]["sha256"].as_str().unwrap().to_string();
    let (status, saved) = save(&fx, "plans/big.json", &text, Some(&sha), None).await;
    assert_eq!(status, StatusCode::OK, "{saved}");
    assert_eq!(saved["written"], false);
}

#[tokio::test]
async fn check_runs_the_cli_on_a_private_scratch_copy() {
    let fx = Fx::new();
    let verdict = json!({"schema": "blut.plan-check/v1", "accepted": false,
        "spec": "whatever", "error": "stage 'nope' is not in any registered cookbook",
        "recipes_registered": 3});
    fx.fake_tools(&verdict, 1);
    let text = "{\"name\":\"buffer\",\"nodes\":[{\"stage\":\"nope\"}]}";
    let (status, checked) = send(
        fx.app(),
        "POST",
        "/api/plan/check",
        Some(json!({"text": text}).to_string()),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{checked}");
    // The verdict is passed through as the CLI printed it.
    assert_eq!(checked["verdict"], verdict);
    assert_eq!(checked["exit_code"], 1);
    assert_eq!(checked["stderr"], "a note on stderr\n");

    let argv = std::fs::read_to_string(fx.tools().join("check-argv")).unwrap();
    let argv: Vec<&str> = argv.lines().collect();
    assert_eq!(argv.len(), 4, "{argv:?}");
    assert_eq!(&argv[..2], ["plan", "check"]);
    assert_eq!(argv[3], "--json");
    let scratch = Path::new(argv[2]);
    assert!(scratch.starts_with(fx.state_dir()), "{scratch:?}");
    assert!(!scratch.starts_with(&fx.ws));
    // The CLI saw the buffer, and the scratch file is gone.
    assert_eq!(
        std::fs::read_to_string(fx.tools().join("check-seen")).unwrap(),
        text
    );
    assert!(!scratch.exists(), "the scratch file was left behind");
    // Nothing was written into the workspace.
    let names: Vec<_> = std::fs::read_dir(fx.ws.join("plans")).unwrap().collect();
    assert!(names.is_empty());

    // A CLI that prints no verdict is an error, not an empty verdict.
    std::fs::write(fx.tools().join("verdict.json"), "not json").unwrap();
    let (status, why) = send(
        fx.app(),
        "POST",
        "/api/plan/check",
        Some(json!({"text": text}).to_string()),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{why}");
    assert!(
        why["error"].as_str().unwrap().contains("a note on stderr"),
        "{why}"
    );
}

#[tokio::test]
async fn the_catalog_is_the_clis_export() {
    let fx = Fx::new();
    let (status, catalog) = send(fx.app(), "GET", "/api/plan/catalog", None, None).await;
    assert_eq!(status, StatusCode::OK, "{catalog}");
    assert_eq!(catalog["stages"][0]["name"], "demo.make");
    let argv = std::fs::read_to_string(fx.tools().join("catalog-argv")).unwrap();
    assert_eq!(
        argv.lines().collect::<Vec<_>>(),
        ["catalog", "export", "--json"]
    );
}

#[tokio::test]
async fn a_star_script_is_evaluated_out_of_process_and_stays_read_only() {
    let fx = Fx::new();
    fx.put_file(
        "plans/s.star",
        b"def build(args):\n    add(\"demo.make\")\n",
    );
    let (status, opened) = open(&fx, "plans/s.star").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(opened["kind"], "starlark");
    assert_eq!(opened["writable"], false);
    assert!(opened.get("plan").is_none());

    let (status, evaluated) = send(
        fx.app(),
        "POST",
        "/api/plan/star",
        Some(json!({"path": "plans/s.star"}).to_string()),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{evaluated}");
    assert_eq!(evaluated["version"]["sha256"], opened["version"]["sha256"]);
    let text = evaluated["text"].as_str().unwrap();
    assert_eq!(blut_web::gui::types::is_canonical(text), Some(true));
    assert!(text.contains("18446744073709551615"), "{text}");
    let argv = std::fs::read_to_string(fx.tools().join("dsl-argv")).unwrap();
    let argv: Vec<&str> = argv.lines().collect();
    assert_eq!(&argv[1..], ["--args", "{}"]);
    assert!(Path::new(argv[0]).starts_with(fx.state_dir()));
    assert!(!Path::new(argv[0]).exists());

    // "Save as JSON" is an ordinary create.
    let (status, saved) = save(&fx, "plans/s.json", text, None, None).await;
    assert_eq!(status, StatusCode::OK, "{saved}");

    // A refusal names the script by its workspace path.
    fx.put_file("plans/bad.star", b"fail\n");
    let (status, why) = send(
        fx.app(),
        "POST",
        "/api/plan/star",
        Some(json!({"path": "plans/bad.star"}).to_string()),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{why}");
    let message = why["diagnostics"][0]["message"].as_str().unwrap();
    assert!(
        message.contains("error: plans/bad.star:1: no build"),
        "{message}"
    );
    // Only `.star` files are evaluated.
    let (status, _) = send(
        fx.app(),
        "POST",
        "/api/plan/star",
        Some(json!({"path": "plans/s.json"}).to_string()),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[cfg(unix)]
#[tokio::test]
async fn paths_that_leave_the_workspace_are_refused_for_open_and_save() {
    let fx = Fx::new();
    let outside = fx.dir.path().join("secret.json");
    std::fs::write(&outside, b"{\"k\":1}").unwrap();
    std::os::unix::fs::symlink(&outside, fx.ws.join("plans/escape.json")).unwrap();
    std::os::unix::fs::symlink(fx.dir.path(), fx.ws.join("up")).unwrap();
    let absolute = outside.display().to_string();
    let cases: [(&str, StatusCode); 5] = [
        ("../secret.json", StatusCode::BAD_REQUEST),
        ("plans/../../secret.json", StatusCode::BAD_REQUEST),
        (&absolute, StatusCode::BAD_REQUEST),
        ("plans/escape.json", StatusCode::FORBIDDEN),
        ("up/secret.json", StatusCode::FORBIDDEN),
    ];
    for (rel, want) in &cases {
        let (status, why) = open(&fx, rel).await;
        assert_eq!(status, *want, "open {rel}: {why}");
        assert!(why["text"].is_null(), "open {rel} leaked the file");
    }
    // Writes are refused the same way: through a link, out of the
    // workspace, or by an absolute path. Nothing outside changes.
    for (rel, _) in &cases {
        let (status, why) = save(&fx, rel, "{\"pwned\":true}", None, None).await;
        assert!(
            status == StatusCode::BAD_REQUEST
                || status == StatusCode::FORBIDDEN
                || status == StatusCode::NOT_FOUND,
            "save {rel}: {status} {why}"
        );
    }
    assert_eq!(std::fs::read(&outside).unwrap(), b"{\"k\":1}");
    let around: Vec<_> = std::fs::read_dir(fx.dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    assert!(!around.iter().any(|n| n.ends_with(".tmp")), "{around:?}");
    assert!(around.contains(&"secret.json".to_string()));
}

#[tokio::test]
async fn a_viewer_can_open_and_check_but_not_save_and_the_denial_is_audited() {
    let fx = Fx::new().with_store();
    let path = fx.put_file("plans/p.json", b"{\"name\":\"p\",\"nodes\":[]}\n");
    let (status, opened) = send(
        fx.app(),
        "GET",
        "/api/plan/file?path=plans%2Fp.json",
        None,
        Some(VIEWER),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{opened}");
    let sha = opened["version"]["sha256"].as_str().unwrap().to_string();
    let (status, _) = send(
        fx.app(),
        "POST",
        "/api/plan/check",
        Some(json!({"text": "{}"}).to_string()),
        Some(VIEWER),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let (status, why) = save(
        &fx,
        "plans/p.json",
        "{\"name\":\"q\",\"nodes\":[]}",
        Some(&sha),
        Some(VIEWER),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{why}");
    assert_eq!(
        std::fs::read(&path).unwrap(),
        b"{\"name\":\"p\",\"nodes\":[]}\n"
    );
    let rows = fx.audit_rows();
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0]["allowed"], false);
    assert_eq!(rows[0]["actor"], "viewer-1");
    assert_eq!(rows[0]["action"], "plan_edit");
    assert_eq!(rows[0]["tenant"], "default");

    // The denial comes before the body is read: even a malformed body is a
    // 403 for a viewer, and is audited.
    let (status, _) = send(
        fx.app(),
        "PUT",
        "/api/plan/file",
        Some("{".into()),
        Some(VIEWER),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(fx.audit_rows().len(), 2);

    // An operator store token and the launch token may save; each is
    // audited as itself.
    let (status, saved) = save(
        &fx,
        "plans/p.json",
        "{\"name\":\"q\",\"nodes\":[]}",
        Some(&sha),
        Some(OPERATOR),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{saved}");
    let new_sha = saved["version"]["sha256"].as_str().unwrap().to_string();
    let (status, _) = save(
        &fx,
        "plans/p.json",
        "{\"name\":\"r\",\"nodes\":[]}",
        Some(&new_sha),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let rows = fx.audit_rows();
    let allowed: Vec<(&Value, &Value)> = rows[2..]
        .iter()
        .map(|r| (&r["actor"], &r["allowed"]))
        .collect();
    assert_eq!(
        allowed,
        [
            (&json!("operator-1"), &json!(true)),
            (&json!("gui-launch"), &json!(true))
        ]
    );
    assert!(rows.iter().all(|r| r["action"] == "plan_edit"));
}

#[tokio::test]
async fn the_listing_names_the_files_the_editor_opens() {
    let fx = Fx::new();
    fx.put_file("plans/a.json", b"{}");
    fx.put_file("plans/b.star", b"");
    fx.put_file("notes.txt", b"x");
    let (status, listing) = send(fx.app(), "GET", "/api/plan/files", None, None).await;
    assert_eq!(status, StatusCode::OK, "{listing}");
    let paths: Vec<&str> = listing["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["path"].as_str().unwrap())
        .collect();
    assert_eq!(paths, ["plans/a.json", "plans/b.star"]);
}

#[tokio::test]
async fn structural_problems_are_reported_on_every_edit() {
    let fx = Fx::new();
    let (status, why) = apply(&fx, "{\"name\":\"x\",\"nodes\":[],\"colour\":1}", json!([])).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(
        why["diagnostics"][0]["message"]
            .as_str()
            .unwrap()
            .contains("unknown field `colour`"),
        "{why}"
    );
    let (status, edited) = apply(
        &fx,
        "{\"name\":\"x\",\"nodes\":[{\"stage\":\"a\"}],\"edges\":[[0,4]]}",
        json!([{"op": "add_node", "node": {"stage": ""}}]),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{edited}");
    let fields: Vec<&str> = edited["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d["field"].as_str().unwrap())
        .collect();
    assert_eq!(fields, ["stage", "edges[0]"]);
    assert_eq!(edited["diagnostics"][0]["node"], 1);
}

#[tokio::test]
async fn the_layout_is_its_golden() {
    let fx = Fx::new();
    let text = golden("gui_layout_plan.json");
    let (status, parsed) = apply(&fx, &text, json!([])).await;
    assert_eq!(status, StatusCode::OK, "{parsed}");
    let want: Value = serde_json::from_str(&golden("gui_layout.json")).unwrap();
    assert_eq!(
        parsed["plan"]["layout"], want,
        "the layout moved; regenerate {LAYOUT_GOLDEN} only if that is intended"
    );
    // Opened from disk, the same plan is drawn the same way.
    fx.put_file("plans/l.json", text.as_bytes());
    let (_, opened) = open(&fx, "plans/l.json").await;
    assert_eq!(opened["plan"]["layout"], want);
}

/// Write the layout golden. Run by hand, and only for an intended change.
#[tokio::test]
#[ignore = "writes tests/goldens/gui_layout.json"]
async fn regenerate_layout_golden() {
    let fx = Fx::new();
    let (_, parsed) = apply(&fx, &golden("gui_layout_plan.json"), json!([])).await;
    let mut text = serde_json::to_string_pretty(&parsed["plan"]["layout"]).unwrap();
    text.push('\n');
    std::fs::write(
        Path::new(env!("CARGO_MANIFEST_DIR")).join(LAYOUT_GOLDEN),
        text,
    )
    .unwrap();
}

#[tokio::test]
async fn the_page_passes_the_shared_policy_and_builds_no_html_from_strings() {
    use sha2::{Digest as _, Sha256};
    let fx = Fx::new();
    let res = fx
        .app()
        .oneshot(Request::get("/plan").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let csp = res.headers()[header::CONTENT_SECURITY_POLICY]
        .to_str()
        .unwrap()
        .to_string();
    let html = String::from_utf8(
        axum::body::to_bytes(res.into_body(), 4 << 20)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    // One inline script, allowed by its hash and nothing else.
    let start = html.find("<script>").unwrap() + "<script>".len();
    let end = html[start..].find("</script>").unwrap() + start;
    let script = &html[start..end];
    let hash = {
        let digest = Sha256::digest(script.as_bytes());
        // The same standard base64 the policy uses.
        let mut b64 = String::new();
        const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for c in digest.chunks(3) {
            let n = (u32::from(c[0]) << 16)
                | (u32::from(*c.get(1).unwrap_or(&0)) << 8)
                | u32::from(*c.get(2).unwrap_or(&0));
            for i in 0..4 {
                b64.push(if i <= c.len() {
                    char::from(A[((n >> (18 - 6 * i)) & 63) as usize])
                } else {
                    '='
                });
            }
        }
        b64
    };
    assert!(
        csp.contains(&format!("script-src 'sha256-{hash}';")),
        "{csp}"
    );
    assert!(!csp.contains("unsafe"), "{csp}");
    assert_eq!(html.matches("<script").count(), 1);
    for banned in [
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        " style=",
        " onclick=",
        "localStorage",
        "sessionStorage",
    ] {
        assert!(!html.contains(banned), "the page contains {banned}");
    }
    // The views and actions docs/GUI.md §3 names are there.
    for id in [
        "id=\"graph\"",
        "id=\"raw\"",
        "id=\"panel\"",
        "id=\"nodes\"",
        "id=\"edges\"",
        "id=\"gates\"",
        "id=\"expansions\"",
        "id=\"check\"",
        "id=\"save\"",
        "id=\"run\"",
        "id=\"import\"",
        "id=\"export\"",
        "id=\"star\"",
    ] {
        assert!(html.contains(id), "the page has no {id}");
    }
    // It calls the other packages' routes by their seam paths.
    for route in [
        "/api/plan/run",
        "/api/plan/runs/",
        "/api/comfy/import",
        "/api/comfy/export",
    ] {
        assert!(script.contains(route), "the page does not call {route}");
    }
}

// ── limits: every answer is bounded, not only every request ─────────────

const MAX_FILE: usize = blut_web::gui::types::MAX_FILE_BYTES;
const MAX_DIAGNOSTICS: usize = blut_web::gui::editor::structure::MAX_DIAGNOSTICS;

/// `POST /api/plan/apply` of `text` with no edits, and the answer's size.
async fn apply_sized(fx: &Fx, text: &str) -> (StatusCode, usize, Value) {
    send_sized(
        fx.app(),
        "POST",
        "/api/plan/apply",
        Some(json!({"text": text, "ops": []}).to_string()),
        None,
    )
    .await
}

/// `GET /api/plan/file` of `rel`, and the answer's size.
async fn open_sized(fx: &Fx, rel: &str) -> (StatusCode, usize, Value) {
    send_sized(
        fx.app(),
        "GET",
        &format!("/api/plan/file?path={}", enc(rel)),
        None,
        None,
    )
    .await
}

/// A plan of `edges` edges `[0,0]` and no nodes, inside `depth` templates
/// (each the one expansion of a one-node plan around it). Two problems per
/// edge; and indentation grows with the depth, so its canonical text grows
/// with it too.
fn bad_edges(edges: usize, depth: usize) -> String {
    let mut text = format!(
        "{{\"name\":\"in\",\"nodes\":[],\"edges\":[{}]}}",
        vec!["[0,0]"; edges].join(",")
    );
    for _ in 0..depth {
        text = format!(
            "{{\"name\":\"t\",\"nodes\":[{{\"stage\":\"s\"}}],\"expansions\":[{{\"parent\":0,\"template\":{text}}}]}}"
        );
    }
    text
}

/// A plan of `nodes` nodes whose args are `depth` nested arrays: 2·depth
/// bytes each, rendered as pretty JSON in about depth² bytes.
fn deep_args(nodes: usize, depth: usize) -> String {
    let args = format!("{}{}", "[".repeat(depth), "]".repeat(depth));
    let node = format!("{{\"stage\":\"s\",\"args\":{args}}}");
    format!(
        "{{\"name\":\"deep\",\"nodes\":[{}]}}",
        vec![node.as_str(); nodes].join(",")
    )
}

#[tokio::test]
async fn apply_refuses_a_buffer_over_the_file_limit_as_check_does() {
    let fx = Fx::new();
    let text = format!(
        "{{\"name\":\"big\",\"nodes\":[{{\"stage\":\"s\",\"args\":\"{}\"}}]}}",
        "x".repeat(MAX_FILE + 1024)
    );
    assert!(json!({"text": text}).to_string().len() < 2 * MAX_FILE);
    let (status, size, why) = apply_sized(&fx, &text).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{why}");
    assert!(size < 1024, "{size}");
    let (status, _) = send(
        fx.app(),
        "POST",
        "/api/plan/check",
        Some(json!({"text": text}).to_string()),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);

    // The buffer's own size is what is refused, not its rendering: a small
    // plan padded past the limit with whitespace, whose canonical text is
    // tiny, is refused as well.
    let padded = format!("{}{}", golden("gui_plan_knobs.json"), " ".repeat(MAX_FILE));
    assert!(padded.len() > MAX_FILE);
    let (status, size, why) = apply_sized(&fx, &padded).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{why}");
    assert!(size < 1024, "{size}");
    // One byte less of padding is within the limit.
    let (status, _, parsed) = apply_sized(&fx, &padded[..MAX_FILE]).await;
    assert_eq!(status, StatusCode::OK, "{parsed}");
    assert_eq!(parsed["canonical"], false);
}

#[tokio::test]
async fn apply_refuses_more_edits_than_one_request_carries() {
    let fx = Fx::new();
    let text = golden("gui_plan_knobs.json");
    let renames = |n: usize| -> Value {
        (0..n)
            .map(|i| json!({"op": "set_name", "name": format!("n{i}")}))
            .collect()
    };
    let max = blut_web::gui::editor::ops::MAX_OPS;
    let (status, edited) = apply(&fx, &text, renames(max)).await;
    assert_eq!(status, StatusCode::OK, "{edited}");
    assert_eq!(edited["plan"]["spec"]["name"], format!("n{}", max - 1));
    let (status, why) = apply(&fx, &text, renames(max + 1)).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{why}");
    assert!(
        why["error"]
            .as_str()
            .unwrap()
            .contains(&format!("at most {max}")),
        "{why}"
    );
}

/// `apply` checks the buffer's size, and counts and measures its edits, on
/// the text sent, before it parses an edit: a request past a limit is
/// refused as such (413) whatever its edits hold, since an edit's args
/// parse to about 60 times their text. Before, the edits were parsed as the
/// body was, and these were refused (422) for the edit that is not one,
/// after it was parsed with the rest.
#[tokio::test]
async fn apply_judges_its_limits_before_it_parses_an_edit() {
    use blut_web::gui::editor::ops::{MAX_EDIT_BYTES, MAX_OPS};
    let fx = Fx::new();
    let knobs = golden("gui_plan_knobs.json");
    let not_an_edit = json!({"op": "no_such_edit"});
    let rename = |i: usize| json!({"op": "set_name", "name": format!("n{i}")});
    // A buffer over the file limit.
    let big = format!("{knobs}{}", " ".repeat(MAX_FILE));
    // More edits than one request carries, the first not an edit.
    let many: Vec<Value> = std::iter::once(not_an_edit.clone())
        .chain((0..MAX_OPS).map(rename))
        .collect();
    // Edits longer together than the limit, the first not an edit.
    let long = vec![
        not_an_edit.clone(),
        json!({"op": "set_name", "name": "x".repeat(MAX_EDIT_BYTES)}),
    ];
    for (text, ops, says) in [
        (&big, json!([not_an_edit]), "the plan is over"),
        (&knobs, Value::from(many), "edits in one request"),
        (&knobs, Value::from(long), "bytes of JSON"),
    ] {
        let (status, why) = apply(&fx, text, ops).await;
        assert_eq!(
            status,
            StatusCode::PAYLOAD_TOO_LARGE,
            "{says}: {}",
            why["error"]
        );
        assert!(
            why["error"].as_str().unwrap().contains(says),
            "{says}: {}",
            why["error"]
        );
    }
    // Within the limits, the edit that is not one is refused for what it is.
    let (status, why) = apply(&fx, &knobs, json!([rename(0), not_an_edit])).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{why}");
    assert!(
        why["error"]
            .as_str()
            .unwrap()
            .starts_with("bad request body: edit 1: "),
        "{why}"
    );
    // Edits up to the limit are applied: their length is the text sent.
    let edit = |len: usize| {
        let head = r#"{"op":"set_name","name":"n""#;
        format!("{head}{}}}", " ".repeat(len - head.len() - 1))
    };
    for (len, want) in [
        (MAX_EDIT_BYTES, StatusCode::OK),
        (MAX_EDIT_BYTES + 1, StatusCode::PAYLOAD_TOO_LARGE),
    ] {
        let body = format!(
            r#"{{"text":{},"ops":[{}]}}"#,
            json!(knobs.as_str()),
            edit(len)
        );
        let (status, why) = send(fx.app(), "POST", "/api/plan/apply", Some(body), None).await;
        assert_eq!(status, want, "{len}: {}", why["error"]);
    }
}

#[tokio::test]
async fn many_problems_are_capped_with_one_saying_so() {
    let fx = Fx::new();
    // 240 KB of plan, 80 000 problems: 10.7 MB of diagnostics before.
    let text = bad_edges(40_000, 0);
    for (status, size, answer) in [apply_sized(&fx, &text).await, {
        fx.put_file("plans/many.json", text.as_bytes());
        open_sized(&fx, "plans/many.json").await
    }] {
        assert_eq!(status, StatusCode::OK);
        let diagnostics = answer["diagnostics"].as_array().unwrap();
        assert_eq!(diagnostics.len(), MAX_DIAGNOSTICS + 1);
        let last = diagnostics[MAX_DIAGNOSTICS]["message"].as_str().unwrap();
        assert!(last.starts_with("only the first 1000"), "{last}");
        // The diagnostics are a small part of the answer, which is about
        // the plan's text, canonical text (five times the 6-byte edges here)
        // and spec.
        assert!(
            answer["diagnostics"].to_string().len() < 150 * 1024,
            "{}",
            answer["diagnostics"].to_string().len()
        );
        assert!(size < MAX_FILE, "{size}");
    }
}

#[tokio::test]
async fn a_deeply_nested_plan_is_refused_or_shown_without_a_graph_in_bounded_answers() {
    let fx = Fx::new();
    // 40 templates deep and 40 000 bad edges at the bottom: 240 KB of
    // plan, over 40 MB of canonical text and 160 MB of diagnostics before.
    let text = bad_edges(40_000, 40);
    assert!(text.len() < 300_000);
    let (status, size, why) = apply_sized(&fx, &text).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{why}");
    assert!(size < 1024, "{size}");

    fx.put_file("plans/deep.json", text.as_bytes());
    let (status, size, opened) = open_sized(&fx, "plans/deep.json").await;
    assert_eq!(status, StatusCode::OK);
    assert!(opened.get("plan").is_none(), "no graph view");
    assert_eq!(opened["canonical"], false);
    let diagnostics = opened["diagnostics"].as_array().unwrap();
    // Why there is no graph, and the template past the depth the check
    // follows.
    assert_eq!(diagnostics.len(), 2, "{diagnostics:?}");
    assert!(
        diagnostics[0]["message"]
            .as_str()
            .unwrap()
            .contains("no graph view"),
        "{diagnostics:?}"
    );
    assert!(size < 2 * text.len() + 4096, "{size}");

    // A save answers with the diagnostics, as bounded.
    let sha = opened["version"]["sha256"].as_str().unwrap();
    let (status, size, saved) = send_sized(
        fx.app(),
        "PUT",
        "/api/plan/file",
        Some(json!({"path": "plans/deep.json", "text": text, "base_sha256": sha}).to_string()),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{saved}");
    assert_eq!(saved["canonical"], false);
    assert!(size < 4096, "{size}");
}

#[tokio::test]
async fn node_args_that_render_huge_are_refused_or_shown_without_a_graph() {
    let fx = Fx::new();
    // 262 KB of plan; 59.8 MB from apply and 29.6 MB from open before.
    let text = deep_args(1000, 120);
    let (status, size, why) = apply_sized(&fx, &text).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{why}");
    assert!(size < 1024, "{size}");

    fx.put_file("plans/args.json", text.as_bytes());
    let (status, size, opened) = open_sized(&fx, "plans/args.json").await;
    assert_eq!(status, StatusCode::OK);
    assert!(opened.get("plan").is_none());
    assert!(size < 2 * text.len() + 4096, "{size}");

    // One node of it fits: its args are rendered whole.
    let one = deep_args(1, 120);
    let (status, _, parsed) = apply_sized(&fx, &one).await;
    assert_eq!(status, StatusCode::OK, "{parsed}");
    let args = parsed["plan"]["node_args"][0].as_str().unwrap();
    let value: Value = serde_json::from_str(args).unwrap();
    assert_eq!(
        value.to_string(),
        format!("{}{}", "[".repeat(120), "]".repeat(120))
    );
}

/// serde quotes an unexpected string whole, each U+007F as `\u{7f}`, and
/// an answer escapes that again: 7 times the buffer. A 2 MiB buffer gave a
/// 14.7 MB refusal from `apply` and a 16.8 MB answer from `open` before,
/// and a 4 MiB request body as much again. Every message from a parse is
/// cut to its start and its end, which says what was expected and where.
#[cfg(unix)]
#[tokio::test]
async fn a_parse_message_is_cut_in_every_answer() {
    const SMALL: usize = 4 * 1024;
    let fx = Fx::new();
    let text = quoted_most();
    let cut = |message: &str| {
        message.contains(" bytes left out ...] ")
            && message.contains("expected a sequence at line 1 column ")
    };

    // `apply`: the buffer is not a PlanSpec.
    let (status, size, why) = apply_sized(&fx, &text).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{}", why["error"]);
    assert!(size < SMALL, "{size}");
    let message = why["diagnostics"][0]["message"].as_str().unwrap();
    assert!(
        message.starts_with("not a PlanSpec: invalid type: string \"\\u{7f}\\u{7f}"),
        "{message}"
    );
    assert!(cut(message), "{message}");

    // `open` and `save` answer with the text once and the message cut.
    fx.put_file("plans/q.json", text.as_bytes());
    let (status, size, opened) = open_sized(&fx, "plans/q.json").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(opened["text"], text.as_str());
    assert!(size < text.len() + SMALL, "{size}");
    assert!(cut(opened["diagnostics"][0]["message"].as_str().unwrap()));
    let sha = opened["version"]["sha256"].as_str().unwrap();
    let (status, size, saved) = send_sized(
        fx.app(),
        "PUT",
        "/api/plan/file",
        Some(json!({"path": "plans/q.json", "text": text, "base_sha256": sha}).to_string()),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{saved}");
    assert!(size < SMALL, "{size}");
    assert!(cut(saved["diagnostics"][0]["message"].as_str().unwrap()));

    // A request body that does not parse, and an edit in one (half the
    // length the edits may take together).
    let half = "\u{7f}".repeat(blut_web::gui::editor::ops::MAX_EDIT_BYTES / 2);
    for body in [
        json!({"text": "{}", "ops": text}),
        json!({"text": "{}", "ops": [{"op": "remove_node", "index": half}]}),
    ] {
        let (status, size, why) = send_sized(
            fx.app(),
            "POST",
            "/api/plan/apply",
            Some(body.to_string()),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{}", why["error"]);
        assert!(size < SMALL, "{size}");
        let error = why["error"].as_str().unwrap();
        assert!(error.starts_with("bad request body: "), "{error}");
        assert!(error.contains(" bytes left out ...] "), "{error}");
    }

    // `star`: what `blut-dsl` printed is not a PlanSpec.
    fx.put_file("plans/s.star", b"def build(args):\n    pass\n");
    std::fs::write(fx.tools().join("printed.json"), &text).unwrap();
    fx.dsl_script(&format!(
        "cat '{}'",
        fx.tools().join("printed.json").display()
    ));
    let (status, size, why) = send_sized(
        fx.app(),
        "POST",
        "/api/plan/star",
        Some(json!({"path": "plans/s.star"}).to_string()),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{}", why["error"]);
    assert!(size < SMALL, "{size}");
    assert!(cut(why["diagnostics"][0]["message"].as_str().unwrap()));
}

/// A plan whose canonical text is too large to show is refused (413) by
/// `apply` and `star` with its structural diagnostics, as `open` lists
/// them. The raw view checks each keystroke through `apply` and shows a
/// refusal's diagnostics; it lost the plan's problems before.
#[cfg(unix)]
#[tokio::test]
async fn a_plan_too_large_to_show_keeps_its_diagnostics() {
    let fx = Fx::new();
    // 52 KB of plan, over 2 MiB of canonical text, and an edge to a node it
    // does not have.
    let nested = deep_args(200, 120);
    let text = format!("{},\"edges\":[[0,999]]}}", &nested[..nested.len() - 1]);
    fx.put_file("plans/big.json", text.as_bytes());
    let (status, _, opened) = open_sized(&fx, "plans/big.json").await;
    assert_eq!(status, StatusCode::OK);
    assert!(opened.get("plan").is_none());
    let listed = &opened["diagnostics"];
    assert_eq!(listed.as_array().unwrap().len(), 2, "{listed}");
    assert!(
        listed[0]["message"]
            .as_str()
            .unwrap()
            .contains("no graph view"),
        "{listed}"
    );
    assert!(
        listed[1]["message"]
            .as_str()
            .unwrap()
            .contains("names node 999"),
        "{listed}"
    );

    let (status, _, why) = apply_sized(&fx, &text).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{why}");
    assert_eq!(&why["diagnostics"], listed, "{why}");

    fx.put_file("plans/s.star", b"def build(args):\n    pass\n");
    std::fs::write(fx.tools().join("printed.json"), &text).unwrap();
    fx.dsl_script(&format!(
        "cat '{}'",
        fx.tools().join("printed.json").display()
    ));
    let (status, _, why) = send_sized(
        fx.app(),
        "POST",
        "/api/plan/star",
        Some(json!({"path": "plans/s.star"}).to_string()),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{why}");
    assert_eq!(&why["diagnostics"], listed, "{why}");
}

impl Fx {
    /// Replace the fake `blut-dsl` with a shell script running `body`.
    fn dsl_script(&self, body: &str) {
        std::fs::write(&self.dsl, format!("#!/bin/sh\n{body}\n")).unwrap();
    }
}

#[cfg(unix)]
#[tokio::test]
async fn a_dsl_that_floods_its_output_is_stopped_and_refused() {
    let fx = Fx::new();
    fx.put_file("plans/s.star", b"def build(args):\n    pass\n");
    let star = || {
        send_sized(
            fx.app(),
            "POST",
            "/api/plan/star",
            Some(json!({"path": "plans/s.star"}).to_string()),
            None,
        )
    };
    // 64 MiB of JSON whitespace and then a plan: read in full and accepted
    // before.
    let plan = r#"{"name":"from-star","nodes":[{"stage":"demo.make"}]}"#;
    fx.dsl_script(&format!(
        "head -c 67108864 /dev/zero | tr '\\000' ' '; printf '%s' '{plan}'"
    ));
    let started = std::time::Instant::now();
    let (status, size, why) = star().await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{why}");
    assert!(
        why["error"].as_str().unwrap().contains("on stdout"),
        "{why}"
    );
    assert!(size < 1024, "{size}");
    assert!(started.elapsed() < std::time::Duration::from_secs(20));

    // 3 MiB on stderr and a refusal: the refusal is shown, cut to its end.
    fx.dsl_script(
        "printf 'error: ' >&2; head -c 3145728 /dev/zero | tr '\\000' 'e' >&2; \
         printf 'at the end' >&2; exit 1",
    );
    let (status, size, why) = star().await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{why}");
    let shown = why["diagnostics"][0]["message"].as_str().unwrap();
    assert!(shown.ends_with("eeeat the end"), "{shown}");
    assert!(size < 8 * 1024, "{size}");

    // Stderr without end: read in full before; now drained only so far,
    // then the tool is stopped.
    fx.dsl_script("trap '' PIPE; while :; do head -c 1048576 /dev/zero >&2; done");
    let started = std::time::Instant::now();
    let (status, size, why) = star().await;
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{why}");
    assert!(
        why["error"].as_str().unwrap().contains("on stderr"),
        "{why}"
    );
    assert!(size < 1024, "{size}");
    assert!(started.elapsed() < std::time::Duration::from_secs(20));

    // A plan just under the limit, as blut-dsl prints it (its canonical
    // text), is evaluated.
    let pad = "x".repeat(MAX_FILE - 200);
    let spec = format!(r#"{{"name":"{pad}","nodes":[]}}"#);
    let canonical = blut_web::gui::types::canonical_text(&serde_json::from_str(&spec).unwrap());
    assert!(canonical.len() <= MAX_FILE);
    std::fs::write(fx.tools().join("printed.json"), &canonical).unwrap();
    fx.dsl_script(&format!(
        "cat '{}'",
        fx.tools().join("printed.json").display()
    ));
    let (status, _, evaluated) = star().await;
    assert_eq!(status, StatusCode::OK, "{evaluated}");
    assert_eq!(evaluated["text"].as_str().unwrap(), canonical);
}

impl Fx {
    /// Replace the fake CLI with a shell script running `body`.
    fn cli_script(&self, body: &str) {
        std::fs::write(&self.cli, format!("#!/bin/sh\n{body}\n")).unwrap();
    }
}

/// A buffer of `MAX_FILE` bytes that a refusal quotes back at the most
/// length: `nodes` as a string of U+007F, which serde quotes whole, each one
/// as `\u{7f}`.
fn quoted_most() -> String {
    let fill = MAX_FILE - r#"{"name":"x","nodes":""}"#.len();
    let text = format!(r#"{{"name":"x","nodes":"{}"}}"#, "\u{7f}".repeat(fill));
    assert_eq!(text.len(), MAX_FILE);
    text
}

/// The real CLI quotes the text it refuses on stderr and in its verdict, and
/// both can be several times the buffer. serde quotes an unexpected string
/// escaped as Rust's `Debug` writes it, and the verdict escapes that again:
/// a 2 MiB buffer of U+007F gave the installed CLI a verdict of 14,679,612
/// bytes and 12,582,425 bytes of stderr, and the editor refused it (502),
/// verdict lost, at its 9 MiB limit. The verdict is the answer, and stderr
/// only goes with it. Both are cut in the answer, as every parse message
/// is: the verdict was answered whole before, 14.7 MB of it.
#[cfg(unix)]
#[tokio::test]
async fn a_check_whose_cli_quotes_the_buffer_back_keeps_its_verdict() {
    let fx = Fx::new();
    // The refusal as the CLI writes it, from the same parse: its pretty
    // verdict on stdout and its error on stderr.
    let text = quoted_most();
    let e = serde_json::from_str::<blut::framework::plan_spec::PlanSpec>(&text).unwrap_err();
    let why = format!("PlanSpec JSON does not parse: {e}");
    let verdict = json!({
        "schema": "blut.plan-check/v1",
        "accepted": false,
        "spec": fx.state_dir().join("scratch").join("check-4294967295-18446744073709551615-0123456789abcdef.planspec.json"),
        "error": why,
        "recipes_registered": 1000,
    });
    let printed = serde_json::to_string_pretty(&verdict).unwrap();
    assert!(printed.len() > 7 * MAX_FILE, "{}", printed.len());
    std::fs::write(fx.tools().join("verdict.json"), format!("{printed}\n")).unwrap();
    std::fs::write(
        fx.tools().join("stderr.txt"),
        format!("blut: error: {why}\n"),
    )
    .unwrap();
    fx.cli_script(&format!(
        "cat '{}'; cat '{}' >&2; exit 1",
        fx.tools().join("verdict.json").display(),
        fx.tools().join("stderr.txt").display()
    ));
    let (status, size, checked) = send_sized(
        fx.app(),
        "POST",
        "/api/plan/check",
        Some(json!({"text": text}).to_string()),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{}", checked["error"]);
    let kept = &checked["verdict"];
    for field in ["schema", "accepted", "spec", "recipes_registered"] {
        assert_eq!(kept[field], verdict[field], "{field}");
    }
    assert_eq!(
        kept.as_object().unwrap().len(),
        5,
        "{:?}",
        kept.as_object().map(|o| o.keys().collect::<Vec<_>>())
    );
    let error = kept["error"].as_str().unwrap();
    assert!(
        error.starts_with("PlanSpec JSON does not parse: invalid type: string \"\\u{7f}\\u{7f}"),
        "{error}"
    );
    assert!(error.contains(" bytes left out ...] "), "{error}");
    assert!(
        error.ends_with(&format!(
            "expected a sequence at line 1 column {}",
            e.column()
        )),
        "{error}"
    );
    assert!(
        error.len() <= blut_web::gui::types::MAX_MESSAGE_BYTES + 64,
        "{}",
        error.len()
    );
    assert_eq!(checked["exit_code"], 1);
    let stderr = checked["stderr"].as_str().unwrap();
    assert!(
        stderr.starts_with(
            "blut: error: PlanSpec JSON does not parse: invalid type: string \"\\u{7f}"
        ),
        "{}",
        &stderr[..80]
    );
    assert!(stderr.trim_end().ends_with(&format!(
        "expected a sequence at line 1 column {}",
        e.column()
    )));
    assert!(stderr.contains("bytes of stderr left out"));
    // The verdict's error and stderr's 64 KiB, escaped once more.
    assert!(size < 128 * 1024, "{size}");
}

/// Every slot taken: a request that needs one is refused before it does
/// anything, and goes through once one is free.
#[cfg(unix)]
#[tokio::test]
async fn a_request_that_finds_no_free_slot_is_refused_before_it_starts() {
    use blut_web::gui::editor::slots::{CONCURRENT_TOOLS, CONCURRENT_WORK};
    let fx = Fx::new();
    let canonical = golden("gui_plan_knobs.json");
    let path = fx.put_file("plans/p.json", canonical.as_bytes());
    fx.put_file("plans/s.star", b"def build(args):\n    pass\n");
    let (app, capacity) = fx.app_with_capacity();
    let seen = |name: &str| fx.tools().join(name).exists();

    // The tools.
    let held: Vec<_> = (0..CONCURRENT_TOOLS)
        .map(|_| capacity.tools.take().unwrap())
        .collect();
    for (method, uri, body) in [
        (
            "POST",
            "/api/plan/star",
            Some(json!({"path": "plans/s.star"})),
        ),
        ("POST", "/api/plan/check", Some(json!({"text": canonical}))),
        ("GET", "/api/plan/catalog", None),
    ] {
        let (status, why) = send(app.clone(), method, uri, body.map(|b| b.to_string()), None).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{uri}: {why}");
        assert!(
            why["error"].as_str().unwrap().contains("busy"),
            "{uri}: {why}"
        );
    }
    assert!(
        !seen("dsl-argv") && !seen("check-argv") && !seen("catalog-argv"),
        "no tool ran"
    );
    drop(held);
    let (status, _) = send(app.clone(), "GET", "/api/plan/catalog", None, None).await;
    assert_eq!(status, StatusCode::OK);

    // The work done in process.
    let (status, opened) = send(
        app.clone(),
        "GET",
        "/api/plan/file?path=plans%2Fp.json",
        None,
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let sha = opened["version"]["sha256"].as_str().unwrap().to_string();
    let held: Vec<_> = (0..CONCURRENT_WORK)
        .map(|_| capacity.work.take().unwrap())
        .collect();
    let before = stamp(&path);
    let edited = canonical.replacen("\"name\": \"", "\"name\": \"x", 1);
    assert_ne!(edited, canonical);
    for (method, uri, body) in [
        (
            "GET",
            "/api/plan/file?path=plans%2Fp.json".to_string(),
            None,
        ),
        (
            "POST",
            "/api/plan/apply".to_string(),
            Some(json!({"text": canonical, "ops": []})),
        ),
        (
            "PUT",
            "/api/plan/file".to_string(),
            Some(json!({"path": "plans/p.json", "text": edited, "base_sha256": sha})),
        ),
        // `blut-dsl` runs in a free tools slot, and the plan it printed is
        // parsed and rendered only in a work slot.
        (
            "POST",
            "/api/plan/star".to_string(),
            Some(json!({"path": "plans/s.star"})),
        ),
    ] {
        let (status, why) =
            send(app.clone(), method, &uri, body.map(|b| b.to_string()), None).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{uri}: {why}");
        assert!(
            why["error"].as_str().unwrap().contains("busy"),
            "{uri}: {why}"
        );
    }
    assert!(seen("dsl-argv"), "blut-dsl ran in a tools slot");
    assert_eq!(stamp(&path), before, "the save wrote nothing");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), canonical);
    drop(held);
    let (status, saved) = send(
        app.clone(),
        "PUT",
        "/api/plan/file",
        Some(json!({"path": "plans/p.json", "text": edited, "base_sha256": sha}).to_string()),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{saved}");
    assert_eq!(saved["written"], true);
}

/// A request's body is parsed, and a script read, only once the request
/// holds its slot: with every slot taken, a body that would be refused when
/// parsed (422), or a script that is not there (404), is refused as busy
/// (503). Before, each body was parsed before its slot was taken, and an
/// edit's args or a script's `args` parse to about 60 times their text, so
/// eight refused requests of 4 MiB each held 2 GiB at once.
#[cfg(unix)]
#[tokio::test]
async fn a_body_is_parsed_only_once_its_request_holds_a_slot() {
    use blut_web::gui::editor::slots::{CONCURRENT_TOOLS, CONCURRENT_WORK};
    let fx = Fx::new();
    fx.put_file("plans/s.star", b"def build(args):\n    pass\n");
    let (app, capacity) = fx.app_with_capacity();
    let tools: Vec<_> = (0..CONCURRENT_TOOLS)
        .map(|_| capacity.tools.take().unwrap())
        .collect();
    let work: Vec<_> = (0..CONCURRENT_WORK)
        .map(|_| capacity.work.take().unwrap())
        .collect();
    let requests = [
        ("POST", "/api/plan/apply", json!({"text": 5})),
        (
            "POST",
            "/api/plan/apply",
            json!({"text": "{}", "ops": [{"op": "no_such_edit"}]}),
        ),
        (
            "PUT",
            "/api/plan/file",
            json!({"path": "plans/p.json", "text": 5}),
        ),
        ("POST", "/api/plan/check", json!({"text": 5})),
        ("POST", "/api/plan/star", json!({"path": 5})),
        (
            "POST",
            "/api/plan/star",
            json!({"path": "plans/s.star", "args": 5}),
        ),
        ("POST", "/api/plan/star", json!({"path": "plans/gone.star"})),
    ];
    for (method, uri, body) in &requests {
        let (status, why) = send(app.clone(), method, uri, Some(body.to_string()), None).await;
        assert_eq!(
            status,
            StatusCode::SERVICE_UNAVAILABLE,
            "{uri} {body}: {why}"
        );
        assert!(
            why["error"].as_str().unwrap().contains("busy"),
            "{uri} {body}: {why}"
        );
    }
    // With the slots free, each is refused for what it is.
    drop((tools, work));
    for ((method, uri, body), want) in requests.iter().zip([
        StatusCode::UNPROCESSABLE_ENTITY,
        StatusCode::UNPROCESSABLE_ENTITY,
        StatusCode::UNPROCESSABLE_ENTITY,
        StatusCode::UNPROCESSABLE_ENTITY,
        StatusCode::UNPROCESSABLE_ENTITY,
        StatusCode::BAD_REQUEST,
        StatusCode::NOT_FOUND,
    ]) {
        let (status, why) = send(app.clone(), method, uri, Some(body.to_string()), None).await;
        assert_eq!(status, want, "{uri} {body}: {why}");
    }
    assert!(!fx.tools().join("dsl-argv").exists(), "no script ran");
}

/// A request's body is read in one of a few intake slots, and within a
/// deadline: with every intake slot taken a request is refused (503) before
/// its body is read, and a body that stops arriving is refused (408) once
/// the deadline passes, its slot freed. Before, any number of bodies were
/// read at once, each for as long as its client took, up to 4 MiB each.
#[tokio::test]
async fn bodies_are_read_a_few_at_a_time_and_within_a_deadline() {
    use blut_web::gui::editor::slots::CONCURRENT_INTAKE;
    let fx = Fx::new();
    fx.put_file("plans/s.star", b"def build(args):\n    pass\n");
    let deadline = std::time::Duration::from_millis(300);
    let (app, capacity) = fx.app_with(|gui| gui.editor.body_timeout = deadline);
    let requests = [
        ("POST", "/api/plan/apply", json!({"text": "{}", "ops": []})),
        (
            "PUT",
            "/api/plan/file",
            json!({"path": "plans/new.json", "text": "{}"}),
        ),
        ("POST", "/api/plan/check", json!({"text": "{}"})),
        ("POST", "/api/plan/star", json!({"path": "plans/s.star"})),
    ];
    let held: Vec<_> = (0..CONCURRENT_INTAKE)
        .map(|_| capacity.intake.take().unwrap())
        .collect();
    for (method, uri, body) in &requests {
        let (status, why) = send(app.clone(), method, uri, Some(body.to_string()), None).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{uri}: {why}");
        assert!(
            why["error"].as_str().unwrap().contains("busy"),
            "{uri}: {why}"
        );
    }
    assert!(!fx.ws.join("plans/new.json").exists(), "nothing was saved");
    assert!(
        !fx.tools().join("check-argv").exists(),
        "nothing was checked"
    );
    drop(held);

    // A body that stops arriving halfway, on every route that reads one.
    for (method, uri, _) in &requests {
        let stalled = async_stream::stream! {
            yield Ok::<_, std::io::Error>(axum::body::Bytes::from_static(b"{\"text\":"));
            std::future::pending::<()>().await;
        };
        let req = Request::builder()
            .method(*method)
            .uri(*uri)
            .header("host", HOST)
            .header("origin", "http://127.0.0.1:7838")
            .header("sec-fetch-site", "same-origin")
            .header(header::AUTHORIZATION, format!("Bearer {HEX}"))
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from_stream(stalled))
            .unwrap();
        let started = std::time::Instant::now();
        let res =
            tokio::time::timeout(std::time::Duration::from_secs(10), app.clone().oneshot(req))
                .await
                .unwrap_or_else(|_| panic!("{uri}: no answer while the body stalled"))
                .unwrap();
        assert_eq!(res.status(), StatusCode::REQUEST_TIMEOUT, "{uri}");
        assert!(started.elapsed() >= deadline, "{uri}");
        assert_eq!(capacity.intake.free(), CONCURRENT_INTAKE, "{uri}");
    }
    // And a body that arrives is read as before.
    let (status, why) = send(
        app.clone(),
        "POST",
        "/api/plan/apply",
        Some(json!({"text": "{\"name\":\"p\",\"nodes\":[]}", "ops": []}).to_string()),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{why}");
}

/// A request whose body has stopped arriving, sent as the page sends one
/// but for the body: `head` and then nothing, or `head` and then a byte
/// every `every`, for ever.
fn trickling(
    uri: &str,
    bearer: &str,
    head: &'static [u8],
    every: Option<std::time::Duration>,
) -> Request<Body> {
    let stream = async_stream::stream! {
        yield Ok::<_, std::io::Error>(axum::body::Bytes::from_static(head));
        loop {
            match every {
                Some(every) => {
                    tokio::time::sleep(every).await;
                    yield Ok(axum::body::Bytes::from_static(b" "));
                }
                None => std::future::pending::<()>().await,
            }
        }
    };
    Request::builder()
        .method("POST")
        .uri(uri)
        .header("host", HOST)
        .header("origin", "http://127.0.0.1:7838")
        .header("sec-fetch-site", "same-origin")
        .header(header::AUTHORIZATION, format!("Bearer {bearer}"))
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from_stream(stream))
        .unwrap()
}

/// A body is read only while its request holds an intake slot: with every
/// slot taken, a request is refused at once, before it reads a byte, not
/// after its body's deadline. Before this test, the slot could be taken
/// after the read and every test still passed.
#[tokio::test]
async fn a_body_is_read_only_while_its_request_holds_an_intake_slot() {
    use blut_web::gui::editor::slots::CONCURRENT_INTAKE;
    let fx = Fx::new();
    // A stalled body would hold its slot this long, past the 5 s this test
    // waits for an answer.
    let deadline = std::time::Duration::from_secs(20);
    let (app, capacity) = fx.app_with(|gui| {
        gui.editor.body_timeout = deadline;
        gui.editor.body_grace = deadline;
    });
    let held: Vec<_> = (0..CONCURRENT_INTAKE)
        .map(|_| capacity.intake.take().unwrap())
        .collect();
    for uri in [
        "/api/plan/apply",
        "/api/plan/file",
        "/api/plan/check",
        "/api/plan/star",
    ] {
        let mut req = trickling(uri, HEX, b"{\"text\":", None);
        if uri == "/api/plan/file" {
            *req.method_mut() = axum::http::Method::PUT;
        }
        let started = std::time::Instant::now();
        let res = tokio::time::timeout(std::time::Duration::from_secs(5), app.clone().oneshot(req))
            .await
            .unwrap_or_else(|_| panic!("{uri}: the request read its body with no slot"))
            .unwrap();
        assert_eq!(res.status(), StatusCode::SERVICE_UNAVAILABLE, "{uri}");
        assert!(started.elapsed() < deadline / 4, "{uri}");
    }
    drop(held);
}

/// One principal reads at most half the intake slots' bodies at once, so a
/// client that holds its bodies open (a viewer's token, or the page's)
/// cannot keep every other one from the editor. Before, any admitted token
/// could hold all 8 with a byte of body each, renewed every 30 s, and every
/// apply, save, check and star from anyone was refused (503).
#[tokio::test]
async fn one_principal_holds_at_most_half_the_intake_slots() {
    use blut_web::gui::editor::slots::{CONCURRENT_INTAKE, INTAKE_PER_PRINCIPAL};
    assert_eq!(INTAKE_PER_PRINCIPAL, CONCURRENT_INTAKE / 2);
    let fx = Fx::new().with_store();
    let (app, capacity) =
        fx.app_with(|gui| gui.editor.body_timeout = std::time::Duration::from_secs(20));
    let stalled: Vec<_> = (0..INTAKE_PER_PRINCIPAL)
        .map(|_| {
            let app = app.clone();
            tokio::spawn(async move {
                app.oneshot(trickling("/api/plan/apply", VIEWER, b"{\"text\":", None))
                    .await
            })
        })
        .collect();
    for _ in 0..200 {
        if capacity.intake.free() == CONCURRENT_INTAKE - INTAKE_PER_PRINCIPAL {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert_eq!(
        capacity.intake.free(),
        CONCURRENT_INTAKE - INTAKE_PER_PRINCIPAL
    );
    let body = json!({"text": "{\"name\":\"p\",\"nodes\":[]}", "ops": []}).to_string();
    // The same principal: refused at once.
    let (status, why) = send(
        app.clone(),
        "POST",
        "/api/plan/apply",
        Some(body.clone()),
        Some(VIEWER),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{why}");
    assert!(why["error"].as_str().unwrap().contains("at once"), "{why}");
    // Another principal, and the page's own token: served.
    for bearer in [Some(OPERATOR), None] {
        let (status, why) = send(
            app.clone(),
            "POST",
            "/api/plan/apply",
            Some(body.clone()),
            bearer,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{bearer:?}: {why}");
    }
    for task in stalled {
        task.abort();
    }
    for _ in 0..200 {
        if capacity.intake.free() == CONCURRENT_INTAKE {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert_eq!(capacity.intake.free(), CONCURRENT_INTAKE);
    // Freed, the viewer is served again.
    let (status, why) = send(
        app.clone(),
        "POST",
        "/api/plan/apply",
        Some(body),
        Some(VIEWER),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{why}");
}

/// A body must keep arriving: after a grace period, at a minimum rate, so
/// holding an intake slot costs a client bandwidth, not a byte now and
/// then. Before, a byte every few seconds held a slot for the whole 30 s.
#[tokio::test]
async fn a_body_that_trickles_is_refused_once_it_falls_below_the_minimum_rate() {
    use blut_web::gui::editor::slots::{BODY_GRACE, CONCURRENT_INTAKE};
    let fx = Fx::new();
    let deadline = std::time::Duration::from_secs(30);
    let (app, capacity) = fx.app_with(|gui| gui.editor.body_timeout = deadline);
    let req = trickling(
        "/api/plan/apply",
        HEX,
        b"{\"text\":",
        Some(std::time::Duration::from_millis(100)),
    );
    let started = std::time::Instant::now();
    let res = tokio::time::timeout(2 * deadline, app.clone().oneshot(req))
        .await
        .unwrap()
        .unwrap();
    let took = started.elapsed();
    assert_eq!(res.status(), StatusCode::REQUEST_TIMEOUT);
    assert!(took >= BODY_GRACE, "{took:?}");
    assert!(
        took < BODY_GRACE + std::time::Duration::from_secs(3),
        "{took:?}"
    );
    let bytes = axum::body::to_bytes(res.into_body(), 1 << 20)
        .await
        .unwrap();
    let why: Value = serde_json::from_slice(&bytes).unwrap();
    assert!(
        why["error"].as_str().unwrap().contains("bytes a second"),
        "{why}"
    );
    assert_eq!(capacity.intake.free(), CONCURRENT_INTAKE);
}

/// Many star requests at once run at most [`CONCURRENT_TOOLS`] `blut-dsl`
/// children together; the rest are refused at once. Before, each request
/// started its own child, up to 1 GiB each.
#[cfg(unix)]
#[tokio::test]
async fn tools_run_a_few_at_a_time_however_many_requests_come() {
    use blut_web::gui::editor::slots::CONCURRENT_TOOLS;
    let fx = Fx::new();
    fx.put_file("plans/s.star", b"def build(args):\n    pass\n");
    let running = fx.tools().join("running");
    std::fs::create_dir_all(&running).unwrap();
    let counts = fx.tools().join("counts");
    // Each child marks itself running, records how many are, and stays two
    // seconds: every request below is in flight within that time.
    fx.dsl_script(&format!(
        "touch '{r}/'$$; ls '{r}' | wc -l >> '{c}'; sleep 2; rm '{r}/'$$; \
         printf '%s' '{{\"name\":\"p\",\"nodes\":[]}}'",
        r = running.display(),
        c = counts.display()
    ));
    let app = fx.app();
    let requests = 2 * CONCURRENT_TOOLS;
    let handles: Vec<_> = (0..requests)
        .map(|_| {
            let app = app.clone();
            tokio::spawn(async move {
                send(
                    app,
                    "POST",
                    "/api/plan/star",
                    Some(json!({"path": "plans/s.star"}).to_string()),
                    None,
                )
                .await
                .0
            })
        })
        .collect();
    let mut statuses = Vec::new();
    for h in handles {
        statuses.push(h.await.unwrap());
    }
    let ok = statuses.iter().filter(|s| **s == StatusCode::OK).count();
    let busy = statuses
        .iter()
        .filter(|s| **s == StatusCode::SERVICE_UNAVAILABLE)
        .count();
    assert_eq!(
        (ok, busy),
        (CONCURRENT_TOOLS, requests - CONCURRENT_TOOLS),
        "{statuses:?}"
    );
    let most = std::fs::read_to_string(&counts)
        .unwrap()
        .lines()
        .map(|l| l.trim().parse::<usize>().unwrap())
        .max()
        .unwrap();
    assert!(most <= CONCURRENT_TOOLS, "{most} ran at once");
}
