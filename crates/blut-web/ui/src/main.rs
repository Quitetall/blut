// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The BLUT dashboard (ADR 0083 M2) — a Leptos CSR app, Rust end-to-end.
//!
//! Talks ONLY to the blut-web sidecar's own `/api` (same origin — the bundle
//! is embedded in and served by that binary), and deserializes the wasm-safe
//! `blut-types` wire types those endpoints emit ([`blut_types::report`]) — the
//! keystone premise: one set of Rust structs on both sides of the wire.
//!
//! Surfaces (deliberately the TUI's read set + the exec bridge):
//! * jobs table (auto-refresh every 5 s, an explicit empty state) → the
//!   selected job's live status tail over the SSE endpoint
//!   (`/api/jobs/{id}/events`) + cancel, which asks first
//! * a recipe launcher (POST /api/jobs through the rbac exec bridge)
//! * lineage lookup: artifact hash → provenance graph summary + model card
//!
//! Every failed request, network errors included, is shown, never dropped.
//!
//! Auth: an optional bearer token (the ADR-0095 store) typed into the nav
//! blut-web puts on every page (`src/pages.rs`), held in memory, and applied
//! when that box changes (Enter or leaving it), not per keystroke. It is attached to every
//! request; the sidecar's custody posture (shared-tenant, restricted-excluded)
//! is enforced SERVER-side — this UI holds no policy.

use leptos::prelude::*;
use leptos::task::spawn_local;
use wasm_bindgen::{JsCast as _, JsValue};
use wasm_bindgen_futures::JsFuture;

use blut_types::report::{ModelCard, ProvenanceGraph};

/// One row of `GET /api/jobs` — mirrors the engine's `JobSummary` wire shape
/// (tolerant: unknown fields ignored, absent ones default).
#[derive(Clone, Debug, Default, PartialEq, serde::Deserialize)]
struct JobRow {
    #[serde(default)]
    id: String,
    #[serde(default)]
    state: serde_json::Value,
    #[serde(default)]
    pid: Option<u32>,
    #[serde(default)]
    output_name: Option<String>,
    #[serde(default)]
    last_loss: Option<f32>,
    #[serde(default)]
    last_step: Option<u32>,
    #[serde(default)]
    final_loss: Option<f32>,
}

impl JobRow {
    fn state_label(&self) -> String {
        match &self.state {
            serde_json::Value::String(s) => s.clone(),
            other => other.to_string(),
        }
    }
}

async fn api_get(token: &str, path: &str) -> Result<gloo_net::http::Response, String> {
    let mut req = gloo_net::http::Request::get(path);
    if !token.is_empty() {
        req = req.header("Authorization", &format!("Bearer {token}"));
    }
    req.send().await.map_err(|e| e.to_string())
}

async fn api_post(
    token: &str,
    path: &str,
    body: serde_json::Value,
) -> Result<gloo_net::http::Response, String> {
    let mut req = gloo_net::http::Request::post(path).header("Content-Type", "application/json");
    if !token.is_empty() {
        req = req.header("Authorization", &format!("Bearer {token}"));
    }
    req.body(body.to_string())
        .map_err(|e| e.to_string())?
        .send()
        .await
        .map_err(|e| e.to_string())
}

/// Surface an HTTP error body's `error` field (the sidecar's uniform shape).
async fn err_of(res: gloo_net::http::Response) -> String {
    let status = res.status();
    let detail = res
        .json::<serde_json::Value>()
        .await
        .ok()
        .and_then(|v| v.get("error").and_then(|e| e.as_str()).map(String::from))
        .unwrap_or_default();
    format!("HTTP {status} {detail}")
}

fn main() {
    console_error_panic_hook_lite();
    leptos::mount::mount_to_body(App);
}

/// A tiny panic-to-console hook (avoids the console_error_panic_hook dep).
fn console_error_panic_hook_lite() {
    std::panic::set_hook(Box::new(|info| {
        leptos::logging::error!("panic: {info}");
    }));
}

/// A JS exception as text.
fn js_err(e: JsValue) -> String {
    e.as_string()
        .or_else(|| {
            e.dyn_ref::<web_sys::js_sys::Error>()
                .map(|e| String::from(e.message()))
        })
        .unwrap_or_else(|| format!("{e:?}"))
}

/// The message line under the nav.
#[derive(Clone, Debug, Default, PartialEq)]
struct Flash {
    text: String,
    error: bool,
}

impl Flash {
    fn info(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            error: false,
        }
    }

    fn error(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            error: true,
        }
    }
}

/// The nav's token box (`#token`), which blut-web puts on every page.
fn nav_token_input() -> Option<web_sys::HtmlInputElement> {
    document()
        .get_element_by_id("token")
        .and_then(|el| el.dyn_into::<web_sys::HtmlInputElement>().ok())
}

#[component]
fn App() -> impl IntoView {
    // Whatever is in the nav's box when the app mounts.
    let token = RwSignal::new(nav_token_input().map(|i| i.value()).unwrap_or_default());
    let flash = RwSignal::new(Flash::default());

    // Apply the token when the box CHANGES (Enter or leaving it), never on
    // each keystroke: every apply re-reads the jobs and the status tail.
    let _apply = window_event_listener(leptos::ev::change, move |ev| {
        if let Some(input) = ev
            .target()
            .and_then(|t| t.dyn_into::<web_sys::HtmlInputElement>().ok())
            && input.id() == "token"
        {
            token.set(input.value());
        }
    });

    view! {
        <p class="flash" class:error=move || flash.get().error>{move || flash.get().text}</p>
        <main>
            <Jobs token=token flash=flash />
            <Launcher token=token flash=flash />
            <Lineage token=token />
        </main>
    }
}

/// `GET /api/jobs`, every failure as text.
async fn fetch_jobs(token: &str) -> Result<Vec<JobRow>, String> {
    let res = api_get(token, "/api/jobs")
        .await
        .map_err(|e| format!("jobs: network error: {e}"))?;
    if !res.ok() {
        return Err(format!("jobs: {}", err_of(res).await));
    }
    res.json::<Vec<JobRow>>()
        .await
        .map_err(|e| format!("jobs: unreadable response: {e}"))
}

/// The most status lines the tail keeps.
const TAIL_KEEP: usize = 200;

/// Server-sent events, parsed from the bytes of a `text/event-stream` body:
/// each event's `data:` lines, joined. Comments (keep-alives) and other
/// fields are skipped.
#[derive(Default)]
struct SseParser {
    pending: Vec<u8>,
    data: Vec<String>,
}

impl SseParser {
    /// Feed `bytes`; the events they complete.
    fn push(&mut self, bytes: &[u8]) -> Vec<String> {
        self.pending.extend_from_slice(bytes);
        let mut out = Vec::new();
        while let Some(nl) = self.pending.iter().position(|&b| b == b'\n') {
            let raw: Vec<u8> = self.pending.drain(..=nl).collect();
            let line = String::from_utf8_lossy(&raw);
            let line = line.trim_end_matches(['\n', '\r']);
            if line.is_empty() {
                if !self.data.is_empty() {
                    out.push(self.data.join("\n"));
                    self.data.clear();
                }
            } else if let Some(data) = line.strip_prefix("data:") {
                self.data
                    .push(data.strip_prefix(' ').unwrap_or(data).to_string());
            }
        }
        out
    }
}

/// Follow job `id`'s status over `GET /api/jobs/{id}/events` (SSE), appending
/// each line to `events` (the last [`TAIL_KEEP`]) until the stream ends or
/// `signal` aborts it. A fetch, not an `EventSource`, because only a fetch
/// can send the bearer header.
async fn tail_events(
    token: &str,
    id: &str,
    signal: Option<&web_sys::AbortSignal>,
    events: RwSignal<Vec<String>>,
) -> Result<(), String> {
    let mut req = gloo_net::http::Request::get(&format!("/api/jobs/{id}/events"))
        .header("Accept", "text/event-stream")
        .abort_signal(signal);
    if !token.is_empty() {
        req = req.header("Authorization", &format!("Bearer {token}"));
    }
    let res = req
        .send()
        .await
        .map_err(|e| format!("network error: {e}"))?;
    if !res.ok() {
        return Err(err_of(res).await);
    }
    let body = res.body().ok_or("the event stream has no body")?;
    let reader = web_sys::ReadableStreamDefaultReader::new(&body).map_err(js_err)?;
    let mut parser = SseParser::default();
    loop {
        let chunk: web_sys::ReadableStreamReadResult = JsFuture::from(reader.read())
            .await
            .map_err(js_err)?
            .unchecked_into();
        if chunk.get_done().unwrap_or(true) {
            return Ok(());
        }
        let bytes = web_sys::js_sys::Uint8Array::new(&chunk.get_value()).to_vec();
        let lines = parser.push(&bytes);
        if !lines.is_empty() {
            events.update(|tail| {
                tail.extend(lines);
                let excess = tail.len().saturating_sub(TAIL_KEEP);
                tail.drain(..excess);
            });
        }
    }
}

#[component]
fn Jobs(token: RwSignal<String>, flash: RwSignal<Flash>) -> impl IntoView {
    // `None` until the first read lands.
    let jobs = RwSignal::new(Option::<Vec<JobRow>>::None);
    let jobs_error = RwSignal::new(Option::<String>::None);
    let selected = RwSignal::new(String::new());
    let events = RwSignal::new(Vec::<String>::new());
    let tail_note = RwSignal::new(String::new());
    let tick = RwSignal::new(0u64);

    // Auto-refresh loop: re-read the jobs table every 5 s, and at once when
    // the token is applied.
    spawn_local(async move {
        loop {
            gloo_timers::future::TimeoutFuture::new(5_000).await;
            tick.update(|t| *t += 1);
        }
    });
    Effect::new(move |_| {
        tick.get();
        let tok = token.get();
        spawn_local(async move {
            match fetch_jobs(&tok).await {
                Ok(list) => {
                    jobs.set(Some(list));
                    jobs_error.set(None);
                }
                Err(e) => jobs_error.set(Some(e)),
            }
        });
    });

    // The selected job's live tail. Selecting another job, or applying a new
    // token, aborts the old stream before the new one starts.
    Effect::new(move |previous: Option<Option<web_sys::AbortController>>| {
        if let Some(Some(old)) = previous {
            old.abort();
        }
        let id = selected.get();
        let tok = token.get();
        events.set(Vec::new());
        tail_note.set(String::new());
        if id.is_empty() {
            return None;
        }
        let ctrl = web_sys::AbortController::new().ok();
        let signal = ctrl.as_ref().map(|c| c.signal());
        tail_note.set("following…".into());
        spawn_local(async move {
            let ended = tail_events(&tok, &id, signal.as_ref(), events).await;
            if signal.as_ref().is_some_and(|s| s.aborted()) {
                return; // replaced by a newer tail
            }
            tail_note.set(match ended {
                Ok(()) => "the stream ended".into(),
                Err(e) => format!("status tail: {e}"),
            });
        });
        ctrl
    });

    let cancel = move |id: String| {
        let asked = window().confirm_with_message(&format!(
            "Cancel job {id}? It gets SIGTERM, then SIGKILL after the grace period."
        ));
        if !matches!(asked, Ok(true)) {
            return;
        }
        let tok = token.get_untracked();
        spawn_local(async move {
            match api_post(
                &tok,
                &format!("/api/jobs/{id}/cancel"),
                serde_json::json!({}),
            )
            .await
            {
                Ok(res) if res.ok() => flash.set(Flash::info(format!("cancel sent to {id}"))),
                Ok(res) => flash.set(Flash::error(format!("cancel {id}: {}", err_of(res).await))),
                Err(e) => flash.set(Flash::error(format!("cancel {id}: network error: {e}"))),
            }
        });
    };

    let empty_note = move || match jobs.get() {
        None if jobs_error.get().is_none() => "reading jobs…",
        Some(list) if list.is_empty() => {
            "No jobs yet. Launch a recipe here, or run one with the CLI."
        }
        _ => "",
    };

    view! {
        <section>
            <h2>"Jobs"</h2>
            <Show when=move || jobs_error.get().is_some()>
                <p class="flash error">{move || jobs_error.get().unwrap_or_default()}</p>
            </Show>
            <table>
                <thead>
                    <tr>
                        <th>"id"</th><th>"state"</th><th>"step"</th><th>"loss"</th><th></th>
                    </tr>
                </thead>
                <tbody>
                    <For each=move || jobs.get().unwrap_or_default() key=|j| j.id.clone() let:j>
                        {
                            let id = j.id.clone();
                            let id2 = j.id.clone();
                            let id3 = j.id.clone();
                            view! {
                                <tr
                                    class:sel=move || selected.get() == id
                                    on:click=move |_| selected.set(id2.clone())
                                >
                                    <td>{j.id.clone()}</td>
                                    <td>{j.state_label()}</td>
                                    <td>{j.last_step.map(|s| s.to_string()).unwrap_or_default()}</td>
                                    <td>{j.final_loss.or(j.last_loss).map(|l| format!("{l:.4}")).unwrap_or_default()}</td>
                                    <td>
                                        <button on:click=move |ev| {
                                            ev.stop_propagation();
                                            cancel(id3.clone());
                                        }>"cancel"</button>
                                    </td>
                                </tr>
                            }
                        }
                    </For>
                </tbody>
            </table>
            <p class="empty">{empty_note}</p>
            <Show when=move || !selected.get().is_empty()>
                <h3>{move || format!("status — {}", selected.get())}</h3>
                <p class="hint">{move || tail_note.get()}</p>
                <pre class="tail">
                    {move || events.get().join("\n")}
                </pre>
            </Show>
        </section>
    }
}

#[component]
fn Launcher(token: RwSignal<String>, flash: RwSignal<Flash>) -> impl IntoView {
    let recipe = RwSignal::new(String::new());
    let args = RwSignal::new(String::from("{}"));

    let launch = move |_| {
        let tok = token.get_untracked();
        let name = recipe.get_untracked();
        let parsed: Result<serde_json::Value, _> = serde_json::from_str(&args.get_untracked());
        let body = match parsed {
            Ok(a) => serde_json::json!({ "recipe": name, "args": a }),
            Err(e) => {
                flash.set(Flash::error(format!("args is not valid JSON: {e}")));
                return;
            }
        };
        spawn_local(async move {
            match api_post(&tok, "/api/jobs", body).await {
                Ok(res) if res.ok() => match res.json::<serde_json::Value>().await {
                    Ok(v) => flash.set(Flash::info(format!(
                        "launched {} (pid {})",
                        v["recipe"].as_str().unwrap_or("?"),
                        v["pid"]
                    ))),
                    Err(e) => flash.set(Flash::error(format!(
                        "launched, but the response was unreadable: {e}"
                    ))),
                },
                Ok(res) => flash.set(Flash::error(format!("launch: {}", err_of(res).await))),
                Err(e) => flash.set(Flash::error(format!("launch: network error: {e}"))),
            }
        });
    };

    view! {
        <section>
            <h2>"Launch"</h2>
            <p class="hint">
                "Runs through the exec bridge: rbac::enforce (operator token) → the CLI, "
                "audited to audit.jsonl."
            </p>
            <input
                placeholder="recipe name"
                prop:value=move || recipe.get()
                on:input=move |ev| recipe.set(event_target_value(&ev))
            />
            <textarea
                rows="3"
                prop:value=move || args.get()
                on:input=move |ev| args.set(event_target_value(&ev))
            ></textarea>
            <button on:click=launch>"run recipe"</button>
        </section>
    }
}

#[component]
fn Lineage(token: RwSignal<String>) -> impl IntoView {
    let hash = RwSignal::new(String::new());
    let summary = RwSignal::new(String::new());
    let card = RwSignal::new(Option::<ModelCard>::None);
    let card_note = RwSignal::new(String::new());

    let look = move |_| {
        let tok = token.get_untracked();
        let h = hash.get_untracked();
        spawn_local(async move {
            match api_get(&tok, &format!("/api/lineage/graph/{h}")).await {
                Ok(res) if res.ok() => match res.json::<ProvenanceGraph>().await {
                    Ok(g) => summary.set(format!(
                        "{} nodes, {} edges upstream of {h}",
                        g.nodes.len(),
                        g.edges.len()
                    )),
                    Err(e) => summary.set(format!("bad graph payload: {e}")),
                },
                Ok(res) => summary.set(err_of(res).await),
                Err(e) => summary.set(format!("network error: {e}")),
            }
        });
        let tok = token.get_untracked();
        let h = hash.get_untracked();
        spawn_local(async move {
            card.set(None);
            card_note.set(String::new());
            match api_get(&tok, &format!("/api/lineage/card/{h}")).await {
                Ok(res) if res.ok() => match res.json::<ModelCard>().await {
                    Ok(c) => card.set(Some(c)),
                    Err(e) => card_note.set(format!("bad model card payload: {e}")),
                },
                Ok(res) if res.status() == 404 => card_note.set("no model card".into()),
                Ok(res) => card_note.set(format!("model card: {}", err_of(res).await)),
                Err(e) => card_note.set(format!("model card: network error: {e}")),
            }
        });
    };

    view! {
        <section>
            <h2>"Lineage"</h2>
            <input
                placeholder="artifact content hash"
                prop:value=move || hash.get()
                on:input=move |ev| hash.set(event_target_value(&ev))
            />
            <button on:click=look>"trace"</button>
            <p>{move || summary.get()}</p>
            <p class="hint">{move || card_note.get()}</p>
            <Show when=move || card.get().is_some()>
                <pre class="tail">
                    {move || {
                        card.get()
                            .and_then(|c| serde_json::to_string_pretty(&c).ok())
                            .unwrap_or_default()
                    }}
                </pre>
            </Show>
        </section>
    }
}
