// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! What finding out whether a buffer is canonical costs (package
//! gui-editor, docs/GUI.md §3, Limits).
//!
//! A plan's canonical text can be a hundred times the plan's own text,
//! because pretty JSON indents each level of nesting. Whether a buffer is
//! its plan's canonical text is decided by rendering no more of it than the
//! buffer's own length, so asking costs about the buffer, not about its
//! rendering. Time does not show the difference reliably; memory does. This
//! binary counts every byte allocated (its own global allocator, so it holds
//! this one test alone) and compares the peak of a question with the peak
//! of parsing the plan, which the question cannot avoid.

use std::alloc::{GlobalAlloc, Layout, System};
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

#[test]
fn asking_whether_a_buffer_is_canonical_costs_about_the_buffer() {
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
    let dir = tempfile::tempdir().unwrap();
    let ws = dir.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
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
    let app = blut_web::build_app(state, Some(gui));
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let body = serde_json::json!({"text": text, "ops": []}).to_string();
    let request = Request::builder()
        .method("POST")
        .uri("/api/plan/apply")
        .header("host", HOST)
        .header("origin", "http://127.0.0.1:7838")
        .header("sec-fetch-site", "same-origin")
        .header(header::AUTHORIZATION, format!("Bearer {HEX}"))
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body))
        .unwrap();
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
