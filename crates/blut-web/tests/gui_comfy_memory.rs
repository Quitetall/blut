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
//!
//! The same holds for what `blut-web comfy run` and `object-info` read
//! from a server: an answer is never parsed into a `serde_json::Value`,
//! which for an answer of many small values is about a hundred times its
//! bytes. Each was, up to the client's 64 MiB limit: GiB in one process,
//! for a stage that declares 256 MiB.
//!
//! Its own test binary, because it installs a global allocator: one that
//! counts the bytes each thread holds, so a test measures the thread that
//! imports, or that runs the client, whatever the other tests are doing.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Duration;

use axum::Router;
use axum::body::Bytes;
use axum::http::header;
use axum::routing::any;
use blut::framework::plan_spec::PlanSpec;
use blut_web::gui::comfy::cli;
use blut_web::gui::comfy::client::{self, Limits, Reach, RunError, RunRequest, ServerUrl};
use blut_web::gui::comfy::convert::{self, MAX_DIAGNOSTICS, MAX_PROMPT_BYTES, NAME_BYTES};
use blut_web::gui::types::{COMFY_STAGE, MAX_FILE_BYTES};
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

// ── what rendering a prompt holds ───────────────────────────────────

/// An API-format prompt of one node whose inputs are arrays nested `depth`
/// deep, as many as fit in about `bytes` of compact JSON. Pretty, each level
/// is indented once more, so its text is about `depth` times larger.
fn deep_prompt(bytes: usize, depth: usize) -> Value {
    let chain: Value =
        serde_json::from_str(&format!("{}{}", "[".repeat(depth), "]".repeat(depth))).unwrap();
    let inputs: Map<String, Value> = (0..bytes / (2 * depth + 8))
        .map(|i| (format!("a{i}"), chain.clone()))
        .collect();
    json!({"9": {"class_type": "SaveImage", "inputs": inputs}})
}

/// Counts what is written to it.
struct Count(usize);

impl std::io::Write for Count {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0 += buf.len();
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// A prompt within the 120 KiB limit as compact JSON whose pretty text is
/// many times the 2 MiB limit of a file is refused having rendered no more
/// than a file of it: the render stops at the budget. Export rendered it
/// whole, as did import with the plan's canonical text (14.8 MB of text for
/// a 120 KiB prompt nested 119 deep, and 40.8 MiB held). A fix that rendered
/// the text and then measured it would pass a test of the refusal alone.
#[test]
fn a_prompt_too_deep_to_render_is_refused_holding_no_more_than_a_file_of_its_text() {
    let prompt = deep_prompt(110 * 1024, 120);
    let compact = serde_json::to_vec(&prompt).unwrap();
    assert!(compact.len() <= MAX_PROMPT_BYTES, "{}", compact.len());
    let mut pretty = Count(0);
    serde_json::to_writer_pretty(&mut pretty, &prompt).unwrap();
    assert!(pretty.0 > 4 * MAX_FILE_BYTES, "{} bytes pretty", pretty.0);
    let over = format!("over the {MAX_FILE_BYTES}-byte limit");

    // Export: against the same export refused before it renders (a knob is
    // set), which does all the rest of the work.
    let plan = |knob: bool| -> PlanSpec {
        let mut node = json!({"stage": COMFY_STAGE, "args": {"prompt": prompt}});
        if knob {
            node["priority"] = json!(1);
        }
        serde_json::from_value(json!({"name": "deep", "nodes": [node]})).unwrap()
    };
    let (knob, deep) = (plan(true), plan(false));
    let (refused, unrendered) = peak_during(|| convert::export(&knob));
    let problems = refused.unwrap_err();
    assert!(
        problems
            .iter()
            .all(|d| d.field.as_deref() == Some("priority")),
        "{problems:#?}"
    );
    let (refused, peak) = peak_during(|| convert::export(&deep));
    let problems = refused.unwrap_err();
    assert_eq!(problems.len(), 1, "{problems:#?}");
    assert!(problems[0].message.contains(&over), "{problems:#?}");
    println!("export held {peak} bytes at once, {unrendered} without rendering");
    // The text grows to its budget at most, in a buffer at most twice that.
    assert!(
        peak <= unrendered + 2 * MAX_FILE_BYTES + (1 << 20),
        "export held {peak} bytes at once, {unrendered} without rendering"
    );

    // Import: against parsing the file, which no conversion can change; the
    // plan holds the prompt parsed and a copy of it.
    let (parsed, parsing) = peak_during(|| serde_json::from_slice::<Value>(&compact).unwrap());
    drop(parsed);
    let (imported, peak) = peak_during(|| convert::import("deep.json", &compact, None, None));
    let problems = imported.unwrap_err();
    assert_eq!(problems.len(), 1, "{problems:#?}");
    assert!(problems[0].message.contains(&over), "{problems:#?}");
    println!("import held {peak} bytes at once, parsing the file {parsing}");
    assert!(
        peak <= 3 * parsing + 2 * MAX_FILE_BYTES + (1 << 20),
        "import held {peak} bytes at once, parsing the file {parsing}"
    );
}

/// An export judges the plan it is given without copying it: its fields and
/// a node's knobs are read from the typed plan. It made a `serde_json::Value`
/// copy of the whole plan, held to the end, and one of the node, before the
/// prompt was measured; a body of a file and more can hold its bulk in an
/// argument the prompt does not use or in another field of the plan, so
/// one export held about three times what parsing the body does.
#[test]
fn an_export_holds_no_copy_of_the_plan() {
    let bulk = Value::Array(vec![json!(0); 200_000]);
    let prompt = json!({"9": {"class_type": "SaveImage", "inputs": {}}});
    for (field, plan) in [
        (
            "args.bulk",
            json!({"name": "bulk", "nodes": [
                {"stage": COMFY_STAGE, "args": {"prompt": prompt, "bulk": bulk}}
            ]}),
        ),
        (
            "expansions",
            json!({"name": "bulk", "nodes": [
                {"stage": COMFY_STAGE, "args": {"prompt": prompt}}
            ], "expansions": [
                {"parent": 0, "template": {"name": "each", "nodes": [{"stage": "x", "args": bulk}]}}
            ]}),
        ),
    ] {
        let plan: PlanSpec = serde_json::from_value(plan).unwrap();
        let (copy, copying) = peak_during(|| serde_json::to_value(&plan).unwrap());
        drop(copy);
        let (exported, peak) = peak_during(|| convert::export(&plan));
        let problems = exported.unwrap_err();
        assert_eq!(problems.len(), 1, "{problems:#?}");
        assert_eq!(problems[0].field.as_deref(), Some(field), "{problems:#?}");
        println!("{field}: export held {peak} bytes at once; a copy of the plan is {copying}");
        assert!(
            copying > 4 << 20 && peak < copying / 16,
            "{field}: export held {peak} bytes at once; a copy of the plan is {copying}"
        );
    }
}

// ── what a server's answers hold ────────────────────────────────────

/// The bytes of each answer below: more than a real answer of its kind
/// needs, and few enough that a debug build reads them in moments.
const ANSWER: usize = 4 << 20;

/// What reading one answer may hold at once: its bytes, room for them
/// twice over, and little else. Parsed into a `serde_json::Value`, each
/// answer here held about a hundred times its bytes.
const ANSWER_CEILING: usize = 3 * ANSWER;

/// About `bytes` of a JSON array of the smallest objects: `{"":0}` is 7
/// bytes of text and some 640 as a `serde_json::Value`.
fn tiny_objects(bytes: usize) -> String {
    let mut text = String::with_capacity(bytes + 8);
    text.push('[');
    while text.len() < bytes {
        text.push_str("{\"\":0},");
    }
    text.push_str("{\"\":0}]");
    text
}

/// A fake ComfyUI on a thread of its own, so what it holds is not counted
/// here: each path answers its text with 200, whatever the method. Its
/// address.
fn fake_comfy(answers: Vec<(&'static str, String)>) -> ServerUrl {
    let (tx, address) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async move {
            let mut app = Router::new();
            for (path, text) in answers {
                let body = Bytes::from(text);
                app = app.route(
                    path,
                    any(move || {
                        let body = body.clone();
                        async move { ([(header::CONTENT_TYPE, "application/json")], body) }
                    }),
                );
            }
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            tx.send(listener.local_addr().unwrap()).unwrap();
            axum::serve(listener, app).await.unwrap();
        });
    });
    ServerUrl::parse(&format!("http://{}", address.recv().unwrap())).unwrap()
}

/// A runtime on this thread, so what the client holds is counted here.
fn here() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
}

/// `blut-web comfy object-info` against an answer of many small values:
/// read and printed as it is parsed, it holds the answer's bytes and no
/// more.
#[test]
fn object_info_of_many_small_values_is_printed_without_parsing_it_into_a_value() {
    let server = fake_comfy(vec![(
        "/object_info",
        format!("{{\"Node\":{}}}", tiny_objects(ANSWER)),
    )]);
    let runtime = here();
    let (printed, peak) = peak_during(|| {
        runtime.block_on(async {
            let info = client::object_info(&server).await?;
            cli::print_object_info(&info, &mut std::io::sink(), cli::MAX_OBJECT_INFO_TEXT)
        })
    });
    printed.unwrap();
    println!("object-info held {peak} bytes at once for an answer of {ANSWER}");
    assert!(
        peak < ANSWER_CEILING,
        "object-info held {peak} bytes at once for an answer of {ANSWER}"
    );
}

/// The prompt `comfy run` sends: one node, which saves nothing.
fn run_request(server: ServerUrl, out: std::path::PathBuf, timeout: Duration) -> RunRequest {
    RunRequest {
        server,
        prompt: json!({"9": {"class_type": "SaveImage", "inputs": {}}}),
        timeout,
        out,
        limits: Limits::default(),
        reach: Reach::ThisMachine,
    }
}

/// `comfy run` against a server whose answer to `POST /prompt` and whose
/// history are many small values besides what the client uses: each is
/// read for the prompt id, the status and the output files, and the rest
/// is dropped as it is read.
#[test]
fn a_runs_answers_of_many_small_values_are_read_without_parsing_them_into_values() {
    let junk = tiny_objects(ANSWER / 3);
    let prompt =
        format!("{{\"prompt_id\":\"p\",\"number\":1,\"node_errors\":{{}},\"junk\":{junk}}}");
    let history = format!(
        "{{\"p\":{{\"prompt\":{junk},\"outputs\":{{\"9\":{{\"images\":{junk}}}}},\
         \"status\":{{\"status_str\":\"success\",\"completed\":true,\"messages\":{junk}}}}}}}"
    );
    let server = fake_comfy(vec![("/prompt", prompt), ("/history/{id}", history)]);
    let dir = tempfile::tempdir().unwrap();
    let request = run_request(server, dir.path().join("out"), Duration::from_secs(60));
    let runtime = here();
    let (ran, peak) =
        peak_during(|| runtime.block_on(client::run(&request, std::future::pending())));
    let result = ran.unwrap_or_else(|e| panic!("{e}"));
    assert!(result.files.is_empty(), "{:?}", result.files);
    println!("the run held {peak} bytes at once for answers of {ANSWER}");
    assert!(
        peak < ANSWER_CEILING,
        "the run held {peak} bytes at once for answers of {ANSWER}"
    );
}

/// A run that times out reads the queue to stop its prompt, and is
/// answered with many small values; the answer to `POST /interrupt` is not
/// read at all, only its status.
#[test]
fn a_stopped_runs_answers_of_many_small_values_are_read_without_parsing_them_into_values() {
    let junk = tiny_objects(ANSWER);
    let server = fake_comfy(vec![
        (
            "/prompt",
            r#"{"prompt_id": "p", "node_errors": {}}"#.to_string(),
        ),
        ("/history/{id}", "{}".to_string()),
        (
            "/queue",
            format!("{{\"queue_pending\":[],\"queue_running\":[[1,\"p\",{junk}]]}}"),
        ),
        ("/interrupt", junk.clone()),
    ]);
    let dir = tempfile::tempdir().unwrap();
    let request = run_request(server, dir.path().join("out"), Duration::from_secs(1));
    let runtime = here();
    let (ran, peak) =
        peak_during(|| runtime.block_on(client::run(&request, std::future::pending())));
    assert_eq!(ran.unwrap_err(), RunError::Timeout { stopped: true });
    println!("the stopped run held {peak} bytes at once for answers of {ANSWER}");
    assert!(
        peak < ANSWER_CEILING,
        "the run held {peak} bytes at once for answers of {ANSWER}"
    );
}
