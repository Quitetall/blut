// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! gui-comfy: what a ComfyUI import holds in memory is bounded by the prompt
//! limit and the file, never by what the file asks to copy (docs/GUI.md §5,
//! "Size"). A primitive's value fed to many inputs, or a long class or node id
//! named in many problems, was copied once per input before any limit
//! applied: a file under the 2 MiB file limit could make tens of GiB, in the
//! web server (`POST /api/comfy/import`) or in `blut-web comfy import`. And
//! a file of many small faults made a message for each, each larger than
//! the bytes that caused it: hundreds of MB from a file under 2 MiB.
//!
//! Its own test binary, because it installs a global allocator: one that
//! counts the bytes each thread holds, so a test measures the thread that
//! imports, whatever the other tests are doing.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use blut_web::gui::comfy::convert::{self, MAX_DIAGNOSTICS, MAX_PROMPT_BYTES, NAME_BYTES};
use blut_web::gui::types::MAX_FILE_BYTES;
use serde_json::{Map, Value, json};

/// The system allocator, counting what each thread holds.
struct Counting;

thread_local! {
    /// The bytes this thread holds: allocated here and not yet freed (a
    /// block freed by another thread is counted there).
    static LIVE: Cell<isize> = const { Cell::new(0) };
    /// The most `LIVE` has been since [`peak_during`] reset it.
    static PEAK: Cell<isize> = const { Cell::new(0) };
}

fn note(delta: isize) {
    // `try_with`: a thread being torn down has no counters left; its frees
    // are not counted.
    let _ = LIVE.try_with(|live| {
        let now = live.get() + delta;
        live.set(now);
        let _ = PEAK.try_with(|peak| peak.set(peak.get().max(now)));
    });
}

// SAFETY: every call goes to `System` unchanged, with the caller's layout and
// pointer; the counters are thread-local cells with constant initializers,
// which neither allocate nor register a destructor.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract for `alloc`, passed on.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            note(layout.size() as isize);
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract for `alloc_zeroed`, passed on.
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            note(layout.size() as isize);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract for `dealloc`, passed on.
        unsafe { System.dealloc(ptr, layout) };
        note(-(layout.size() as isize));
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: the caller's contract for `realloc`, passed on.
        let new = unsafe { System.realloc(ptr, layout, new_size) };
        if !new.is_null() {
            note(new_size as isize - layout.size() as isize);
        }
        new
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// `f()`, and the most bytes this thread held at once while it ran, above
/// what it held before.
fn peak_during<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let start = LIVE.with(Cell::get);
    PEAK.with(|peak| peak.set(start));
    let out = f();
    let peak = PEAK.with(Cell::get);
    (out, usize::try_from(peak - start).unwrap_or(0))
}

/// A value, or a name, of 64 KiB.
const BIG: usize = 64 * 1024;
/// How many times a file names it: copying it that often is 125 MiB.
const MANY: usize = 2000;
/// Far above what importing these files takes (the parsed file, a prompt of
/// at most [`MAX_PROMPT_BYTES`], short messages: a few MiB), and far below
/// copying `BIG` bytes `MANY` times.
const CEILING: usize = 16 << 20;

/// A UI workflow: one primitive holding `BIG` bytes, feeding `inputs`
/// inputs of one node through one link.
fn fan_out(inputs: usize) -> Vec<u8> {
    let inputs: Vec<Value> = (0..inputs)
        .map(|i| json!({"name": format!("a{i}"), "type": "STRING", "link": 1}))
        .collect();
    serde_json::to_vec(&json!({
        "nodes": [
            {"id": 1, "type": "PrimitiveNode", "widgets_values": ["x".repeat(BIG)]},
            {"id": 2, "type": "ShowText", "inputs": inputs}
        ],
        "links": [[1, 1, 0, 2, 0, "STRING"]]
    }))
    .unwrap()
}

#[test]
fn a_primitive_fed_to_many_inputs_is_refused_without_a_copy_for_each() {
    // Fed to one input, the value is in the prompt: the workflow converts.
    let one = convert::import("fan.json", &fan_out(1), None, None).unwrap();
    let value = &one.spec.nodes[0].args["prompt"]["2"]["inputs"]["a0"];
    assert_eq!(value.as_str().map(str::len), Some(BIG));

    let bytes = fan_out(MANY);
    let (imported, peak) = peak_during(|| convert::import("fan.json", &bytes, None, None));
    let problems = imported.unwrap_err();
    assert_eq!(problems.len(), 1, "{problems:#?}");
    assert!(problems[0].message.contains("Q7"), "{problems:#?}");
    assert!(
        problems[0]
            .message
            .contains(&format!("{MAX_PROMPT_BYTES}-byte limit")),
        "{problems:#?}"
    );
    assert!(peak < CEILING, "the import held {peak} bytes at once");
}

#[test]
fn a_long_class_named_in_many_problems_is_cut_short_in_each() {
    // `MANY` inputs with a link but no name: one problem each, about a node
    // whose class is `BIG` bytes.
    let inputs: Vec<Value> = (0..MANY).map(|_| json!({"link": 1})).collect();
    let bytes = serde_json::to_vec(&json!({
        "nodes": [{"id": 1, "type": "C".repeat(BIG), "inputs": inputs}],
        "links": []
    }))
    .unwrap();
    let (imported, peak) = peak_during(|| convert::import("class.json", &bytes, None, None));
    let problems = imported.unwrap_err();
    assert_eq!(problems.total(), MANY, "{:#?}", &problems[..1]);
    assert_eq!(problems.len(), MAX_DIAGNOSTICS);
    for problem in problems.iter() {
        assert!(problem.message.contains("has no `name`"), "{problem:?}");
        assert!(
            problem.message.len() < 1024,
            "{} bytes",
            problem.message.len()
        );
        assert!(problem.message.contains('…'), "{problem:?}");
    }
    assert!(peak < CEILING, "the import held {peak} bytes at once");
}

#[test]
fn a_long_node_id_named_in_many_problems_is_cut_short_in_each() {
    // An API-format node whose id is `BIG` bytes, with `MANY` inputs linking
    // to a node that is not there: one problem each.
    let inputs: Map<String, Value> = (0..MANY)
        .map(|i| (format!("a{i}"), json!(["gone", 0])))
        .collect();
    let id = "9".repeat(BIG);
    let bytes = serde_json::to_vec(&json!({id: {"class_type": "A", "inputs": inputs}})).unwrap();
    let (imported, peak) = peak_during(|| convert::import("id.json", &bytes, None, None));
    let problems = imported.unwrap_err();
    // One problem per input, and one for the id, which is too long to be a
    // plain name.
    assert_eq!(problems.total(), MANY + 1, "{:#?}", &problems[..1]);
    assert!(
        problems
            .iter()
            .any(|d| d.message.contains("not in the prompt")),
        "{:#?}",
        &problems[..1]
    );
    for problem in problems.iter() {
        assert!(
            problem.message.len() < 1024,
            "{} bytes",
            problem.message.len()
        );
    }
    assert!(peak < CEILING, "the import held {peak} bytes at once");
}

/// A character no terminal shows (a tag), which `{:?}` writes as
/// `\u{e0001}`: nine bytes for its four.
const TAG: char = '\u{e0001}';

/// A file of nearly 2 MiB that is one node with about 190,000 inputs, each
/// with a link and no name (one problem each), whose class is a run of
/// [`TAG`]s. Each problem was kept, and each named the class cut to 80
/// characters before it was escaped, so 720 bytes of it; and the file was
/// parsed twice, once to tell its format, with both copies held at once.
/// Now the class is cut after it is escaped, by its bytes, a refusal keeps
/// its first problems and counts the rest, and the file is parsed once, so
/// the import holds little more than the parsed file. The command and the
/// route print and return what it keeps.
#[test]
fn many_problems_about_a_class_that_escapes_long_make_a_bounded_list() {
    let class: String = std::iter::repeat_n(TAG, 200).collect();
    let each = serde_json::to_vec(&json!({"link": 1})).unwrap().len() + 1;
    let n = (MAX_FILE_BYTES - 1024) / each;
    let inputs: Vec<Value> = (0..n).map(|_| json!({"link": 1})).collect();
    let bytes = serde_json::to_vec(&json!({
        "nodes": [{"id": 1, "type": class, "inputs": inputs}],
        "links": []
    }))
    .unwrap();
    assert!(bytes.len() <= MAX_FILE_BYTES, "{} bytes", bytes.len());
    assert!(n > 150_000, "{n} inputs");

    // What parsing the file holds, which no conversion can change.
    let (parsed, parsing) = peak_during(|| serde_json::from_slice::<Value>(&bytes).unwrap());
    drop(parsed);
    let (imported, peak) = peak_during(|| convert::import("tags.json", &bytes, None, None));
    let problems = imported.unwrap_err();
    assert_eq!(problems.total(), n);
    assert_eq!(problems.len(), MAX_DIAGNOSTICS);
    for problem in problems.iter() {
        assert!(problem.message.contains("has no `name`"), "{problem:?}");
        assert!(problem.message.contains("\\u{e0001}"), "{problem:?}");
        assert!(
            problem.message.len() < NAME_BYTES + 128,
            "{} bytes",
            problem.message.len()
        );
    }
    let shown = problems.into_vec();
    assert_eq!(shown.len(), MAX_DIAGNOSTICS + 1);
    let last = &shown[MAX_DIAGNOSTICS].message;
    assert!(
        last.starts_with(&format!("and {} more problems", n - MAX_DIAGNOSTICS)),
        "{last}"
    );
    assert!(
        peak < parsing + CEILING,
        "the import held {peak} bytes at once, parsing the file {parsing}"
    );
}
