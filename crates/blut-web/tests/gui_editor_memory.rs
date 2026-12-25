// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! What the editor's work costs in memory (package gui-editor, docs/GUI.md
//! §3, Limits). Time does not show the differences reliably; memory does.
//! This binary counts every byte allocated (its own global allocator), and
//! its tests take turns ([`ONE_AT_A_TIME`]) so each counts its own.
//!
//! A plan's canonical text can be a hundred times the plan's own text,
//! because pretty JSON indents each level of nesting. Whether a buffer is
//! its plan's canonical text is decided by rendering no more of it than the
//! buffer's own length, so asking costs about the buffer, not about its
//! rendering: the peak of a question is compared with the peak of parsing
//! the plan, which the question cannot avoid.
//!
//! A request body is parsed only in a slot, and parsing can cost about 60
//! times the body (a `serde_json` value of nested arrays), so a request that
//! finds no free slot costs about its body. What a request only passes on,
//! or what is past a limit, is not parsed even in its slot: a script's
//! `args`, and edits too many or too long.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use blut::framework::plan_spec::PlanSpec;
use blut_web::gui::security::LaunchToken;
use blut_web::gui::types::{self, MAX_FILE_BYTES};
use blut_web::gui::{GuiConfig, GuiState};
use tower::util::ServiceExt;

/// The system allocator, counting the bytes live and the most live at once.
struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn grew(by: usize) {
    let live = LIVE.fetch_add(by, Ordering::SeqCst) + by;
    PEAK.fetch_max(live, Ordering::SeqCst);
}

// SAFETY: every method hands the call to `System` unchanged and only counts
// the sizes it was given.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            grew(layout.size());
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            grew(layout.size());
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        LIVE.fetch_sub(layout.size(), Ordering::SeqCst);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            if new_size >= layout.size() {
                grew(new_size - layout.size());
            } else {
                LIVE.fetch_sub(layout.size() - new_size, Ordering::SeqCst);
            }
        }
        p
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Held by each test while it runs: the counts are global.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// `f`'s result, and the most bytes live at once while it ran beyond those
/// live when it started.
fn peak_of<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let base = LIVE.load(Ordering::SeqCst);
    PEAK.store(base, Ordering::SeqCst);
    let out = f();
    (out, PEAK.load(Ordering::SeqCst).saturating_sub(base))
}

const MIB: usize = 1024 * 1024;
const HEX: &str = "0f1e2d3c4b5a69788796a5b4c3d2e1f00f1e2d3c4b5a69788796a5b4c3d2e1f0";
const HOST: &str = "127.0.0.1:7838";

/// A plan of nodes whose args are 120 nested arrays, as many as fit in
/// [`MAX_FILE_BYTES`]: about 2 MiB of text whose canonical text is about
/// 230 MB.
fn deep_args() -> String {
    let args = format!("{}{}", "[".repeat(120), "]".repeat(120));
    let node = format!("{{\"stage\":\"s\",\"args\":{args}}}");
    let nodes = (MAX_FILE_BYTES - 64) / (node.len() + 1);
    let text = format!(
        "{{\"name\":\"deep\",\"nodes\":[{}]}}",
        vec![node.as_str(); nodes].join(",")
    );
    assert!(text.len() <= MAX_FILE_BYTES);
    text
}

/// The app over a new workspace (with `plans/s.star`), its editor's slots,
/// and the directory holding both.
fn app() -> (
    axum::Router,
    blut_web::gui::editor::slots::Capacity,
    tempfile::TempDir,
) {
    let dir = tempfile::tempdir().unwrap();
    let ws = dir.path().join("ws");
    std::fs::create_dir_all(ws.join("plans")).unwrap();
    std::fs::write(ws.join("plans/s.star"), "def build(args):\n    pass\n").unwrap();
    let state = blut_web::AppState {
        tokens: None,
        lineage_path: None,
        // Never run here, but blut-web resolves `--cli` when it starts and
        // refuses one that is missing; `--dsl` as gui_comfy gives it.
        cli: std::path::PathBuf::from("/bin/false"),
        audit_path: dir.path().join("state").join("audit.jsonl"),
        triggers: Default::default(),
    };
    let gui = GuiState::new(
        &state,
        GuiConfig {
            workspace: ws,
            bind: HOST.parse().unwrap(),
            allow_remote: false,
            public_origin: None,
            dsl: std::path::PathBuf::from("blut-dsl"),
        },
        LaunchToken::from_hex(HEX).unwrap(),
    )
    .unwrap();
    let capacity = gui.editor.clone();
    (blut_web::build_app(state, Some(gui)), capacity, dir)
}

/// A request as the page sends it.
fn request(method: &str, uri: &str, body: String) -> Request<Body> {
    Request::builder()
        .method(method)
        .uri(uri)
        .header("host", HOST)
        .header("origin", "http://127.0.0.1:7838")
        .header("sec-fetch-site", "same-origin")
        .header(header::AUTHORIZATION, format!("Bearer {HEX}"))
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body))
        .unwrap()
}

#[test]
fn asking_whether_a_buffer_is_canonical_costs_about_the_buffer() {
    let _turn = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let text = deep_args();

    // What the question cannot avoid: the plan, parsed.
    let (_, parse) = peak_of(|| drop(serde_json::from_str::<PlanSpec>(&text).unwrap()));
    // Rendering the canonical text in full costs over a hundred times the
    // text, beyond the parse; stopping at the text's length costs at most
    // the text (in a buffer that may double as it grows), twice over.
    let bound = parse + 4 * MAX_FILE_BYTES;
    eprintln!(
        "text {} bytes, parse peak {} MiB, bound {} MiB",
        text.len(),
        parse / MIB,
        bound / MIB
    );

    // The shared helper.
    let (canonical, peak) = peak_of(|| types::is_canonical(&text));
    eprintln!("is_canonical peak {} MiB", peak / MIB);
    assert_eq!(canonical, Some(false));
    assert!(peak <= bound, "is_canonical: {} MiB", peak / MIB);

    // The editor's `apply`, which asks it of every buffer it is sent and
    // then refuses this one (413) at its rendering budget.
    let (app, _, _dir) = app();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let body = serde_json::json!({"text": text, "ops": []}).to_string();
    let request = request("POST", "/api/plan/apply", body);
    let (status, peak) =
        peak_of(|| runtime.block_on(async move { app.oneshot(request).await.unwrap().status() }));
    eprintln!("apply peak {} MiB", peak / MIB);
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    // The request's body and its text are held as well: 2 MiB each.
    assert!(
        peak <= bound + 2 * MAX_FILE_BYTES,
        "apply: {} MiB",
        peak / MIB
    );
}

/// `prefix`, then as many 120-deep empty arrays as fit in the largest body
/// an editor route reads, then `suffix`: about 4 MiB that a `serde_json`
/// value holds in about 250 MiB.
fn nested_body(prefix: &str, suffix: &str) -> String {
    let one = format!("{}{}", "[".repeat(120), "]".repeat(120));
    let limit = 2 * MAX_FILE_BYTES + 64 * 1024;
    let n = (limit - prefix.len() - suffix.len()) / (one.len() + 1);
    let body = format!("{prefix}{}{suffix}", vec![one.as_str(); n].join(","));
    assert!(body.len() <= limit && body.len() > limit - 1024);
    body
}

/// With every slot taken, a request is refused (503) at the cost of its
/// body: its edits and its script's `args` are not parsed. Before, each was
/// parsed first, at about 258 MiB a request, however many were refused.
#[test]
fn a_request_that_finds_no_free_slot_costs_about_its_body() {
    let _turn = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (app, capacity, _dir) = app();
    let held: Vec<_> = (0..blut_web::gui::editor::slots::CONCURRENT_WORK)
        .map(|_| capacity.work.take().unwrap())
        .chain(
            (0..blut_web::gui::editor::slots::CONCURRENT_TOOLS)
                .map(|_| capacity.tools.take().unwrap()),
        )
        .collect();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    for (uri, body) in [
        (
            "/api/plan/apply",
            nested_body(
                r#"{"text":"{}","ops":[{"op":"add_node","node":{"stage":"s","args":["#,
                "]}}]}",
            ),
        ),
        (
            "/api/plan/star",
            nested_body(r#"{"path":"plans/s.star","args":{"a":["#, "]}}"),
        ),
    ] {
        let size = body.len();
        let request = request("POST", uri, body);
        let app = app.clone();
        let (status, peak) = peak_of(|| {
            runtime.block_on(async move { app.oneshot(request).await.unwrap().status() })
        });
        eprintln!("{uri}: body {size} bytes, peak {} KiB", peak / 1024);
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{uri}");
        // The body, perhaps copied once as it is read, and the answer.
        assert!(peak <= 2 * size + MIB, "{uri}: {} MiB", peak / MIB);
    }
    drop(held);
}

/// With its slot free, a request still parses only what it may. `star`
/// never parses a script's `args`, and refuses them (413) over the 64 KiB a
/// command-line argument can hold. `apply` counts its edits without
/// holding each one sent, and refuses edits longer than a file together
/// (413) before it parses one. Before, `star` parsed 4 MiB of nested
/// `args` (322 MiB), `apply` kept each of two million edits to count them
/// (66 MiB), and parsed one 4 MiB edit (258 MiB).
#[test]
fn a_request_parses_only_what_it_may_with_its_slot_free() {
    let _turn = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (app, capacity, _dir) = app();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let zeros = {
        let limit = 2 * MAX_FILE_BYTES + 64 * 1024;
        let n = (limit - 64) / 2;
        format!(r#"{{"text":"{{}}","ops":[{}]}}"#, vec!["0"; n].join(","))
    };
    for (uri, body, says) in [
        (
            "/api/plan/star",
            nested_body(r#"{"path":"plans/s.star","args":{"a":["#, "]}}"),
            "args is over",
        ),
        ("/api/plan/apply", zeros, "edits in one request"),
        (
            "/api/plan/apply",
            nested_body(
                r#"{"text":"{}","ops":[{"op":"add_node","node":{"stage":"s","args":["#,
                "]}}]}",
            ),
            "bytes of JSON",
        ),
    ] {
        let size = body.len();
        let request = request("POST", uri, body);
        let app = app.clone();
        let ((status, answer), peak) = peak_of(|| {
            runtime.block_on(async move {
                let res = app.oneshot(request).await.unwrap();
                let status = res.status();
                let bytes = axum::body::to_bytes(res.into_body(), MIB).await.unwrap();
                (status, String::from_utf8(bytes.to_vec()).unwrap())
            })
        });
        eprintln!("{uri}: body {size} bytes, peak {} KiB", peak / 1024);
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{uri}: {answer}");
        assert!(answer.contains(says), "{uri}: {answer}");
        // The body, perhaps copied once as it is read, and the answer.
        assert!(peak <= 2 * size + MIB, "{uri}: {} MiB", peak / MIB);
    }
    assert_eq!(
        (capacity.work.free(), capacity.tools.free()),
        (
            blut_web::gui::editor::slots::CONCURRENT_WORK,
            blut_web::gui::editor::slots::CONCURRENT_TOOLS
        )
    );
}

/// `n` chains of 120 nested single-key objects (`{"":{"":…0…}}`), joined
/// by commas: the text a `serde_json` value holds in about 120 times its
/// length, twice what nested arrays take.
fn nested_objects(n: usize) -> String {
    let one = format!("{}0{}", "{\"\":".repeat(120), "}".repeat(120));
    vec![one.as_str(); n].join(",")
}

/// An `apply` moves each edit's node into the plan; it does not copy it
/// while the edits are alive. And an edit is one node, so the edits of one
/// request are at most `MAX_EDIT_BYTES` (256 KiB) together: with the buffer
/// (at most 2 MiB), a slot parses at most about 2.3 MiB of text, some
/// 270 MiB as values. Before, each added or set node was cloned (an apply
/// of one 2 MiB edit of nested objects peaked at 501 MiB, half of it the
/// clone), and the edits could be 2 MiB.
#[test]
fn an_apply_moves_its_edits_into_the_plan_and_parses_at_most_its_limits() {
    use blut_web::gui::editor::ops::{EditOp, MAX_EDIT_BYTES};
    const LIMIT: usize = 256 * 1024;
    let _turn = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (app, _, _dir) = app();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let edit = |chains: usize| {
        format!(
            r#"{{"op":"add_node","node":{{"stage":"s","args":[{}]}}}}"#,
            nested_objects(chains)
        )
    };
    // Just under the limit: what parsing the edit alone costs, then the
    // whole apply (413: the node's args render past the budget).
    let op = edit((LIMIT - 1024) / 602);
    assert!(op.len() <= LIMIT);
    let (_, parse) = peak_of(|| drop(serde_json::from_str::<EditOp>(&op).unwrap()));
    let body = format!(r#"{{"text":"{{\"name\":\"p\",\"nodes\":[]}}","ops":[{op}]}}"#);
    let size = body.len();
    let app2 = app.clone();
    let (status, peak) = peak_of(|| {
        runtime.block_on(async move {
            app2.oneshot(request("POST", "/api/plan/apply", body))
                .await
                .unwrap()
                .status()
        })
    });
    eprintln!(
        "edit {} bytes parses in {} MiB; apply peak {} MiB",
        op.len(),
        parse / MIB,
        peak / MIB
    );
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    // The edit's parse, once, beside the body and a rendering budget.
    assert!(
        peak <= parse + parse / 2 + 2 * size + 4 * MAX_FILE_BYTES,
        "apply: {} MiB, the edit's parse {} MiB",
        peak / MIB,
        parse / MIB
    );
    // Past the limit: refused before any edit is parsed.
    let op = edit(LIMIT / 602 + 16);
    assert!(op.len() > LIMIT);
    let body = format!(r#"{{"text":"{{}}","ops":[{op}]}}"#);
    let size = body.len();
    let ((status, answer), peak) = peak_of(|| {
        runtime.block_on(async move {
            let res = app
                .oneshot(request("POST", "/api/plan/apply", body))
                .await
                .unwrap();
            let status = res.status();
            let bytes = axum::body::to_bytes(res.into_body(), MIB).await.unwrap();
            (status, String::from_utf8(bytes.to_vec()).unwrap())
        })
    });
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{answer}");
    assert!(answer.contains("bytes of JSON"), "{answer}");
    assert!(peak <= 2 * size + MIB, "{} MiB", peak / MIB);
    assert_eq!(MAX_EDIT_BYTES, LIMIT);
}

/// A parse message is cut holding no more than what it keeps: serde writes
/// its message in one piece, and the cut keeps only its ends of that piece.
/// Before, the whole piece was copied into the tail before it was trimmed
/// (16 MiB for a 16 MiB message).
#[test]
fn a_parse_message_is_cut_holding_no_more_than_it_keeps() {
    let _turn = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let message = "\u{7f}".repeat(16 * MIB);
    let (cut, peak) = peak_of(|| types::bounded(&message));
    eprintln!("cut {} bytes, peak {} bytes", cut.len(), peak);
    assert!(cut.len() < 2 * types::MAX_MESSAGE_BYTES, "{}", cut.len());
    assert!(cut.ends_with("\u{7f}") && cut.contains("bytes left out"));
    assert!(peak < 64 * 1024, "{peak} bytes held to cut it");
}
