// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The HTML pages of the web sidecar: the dashboard (`/`), the queue
//! (`/queue`), the experiments (`/exp`), the plan editor (`/plan`) and the
//! Computer page (`/host`). They share three things:
//!
//! - **One nav** ([`NAV_HTML`]) linking the pages, with the one bearer
//!   token box. A page template marks where it goes with `<!--blut:nav-->`,
//!   its style sheet with `/*blut:nav-css*/` and its script with
//!   `//blut:token-js`.
//! - **One token entry** ([`TOKEN_JS`]): the nav's box is the only place a
//!   page takes the token. It stays in the page's memory (never web
//!   storage, never a cookie) and is sent only to this server's `/api` as a
//!   bearer header. Pages apply it when the box changes (Enter or leaving
//!   it), not on every keystroke.
//! - **One content security policy** ([`Page::new`]): every inline script
//!   and style sheet by its SHA-256, fetches to this server only, nothing
//!   else. The dashboard alone may also load its own wasm-bindgen module from
//!   this server and compile its wasm ([`Scripts::SelfWasm`]).
//!
//! The pages hold no data; every read is a token-gated `/api` call.

use axum::http::header;
use axum::response::{IntoResponse, Response};
use sha2::{Digest as _, Sha256};

/// Where a template takes the nav.
const NAV_SLOT: &str = "<!--blut:nav-->";
/// Where a template's style sheet takes the nav's rules.
const NAV_CSS_SLOT: &str = "/*blut:nav-css*/";
/// Where a template's script takes the token code.
const TOKEN_JS_SLOT: &str = "//blut:token-js";

/// The nav every page starts with.
pub(crate) const NAV_HTML: &str = r#"<nav class="blut-nav">
  <strong>BLUT</strong>
  <a href="/">dashboard</a>
  <a href="/queue">queue</a>
  <a href="/exp">experiments</a>
  <a href="/plan">editor</a>
  <a href="/host">computer</a>
  <span class="blut-nav-spacer"></span>
  <input id="token" type="password" placeholder="bearer token (optional on loopback; Enter applies)" autocomplete="off" aria-label="bearer token">
</nav>"#;

/// The nav's style rules.
const NAV_CSS: &str = "\
nav.blut-nav { display: flex; gap: 1.2em; align-items: center; flex-wrap: wrap; \
padding: 0.6em 1em; border-bottom: 1px solid #263238; background: #0d1117; \
font-family: ui-monospace, Menlo, monospace; }
nav.blut-nav strong { color: #80cbc4; letter-spacing: 2px; }
nav.blut-nav a { color: #4fc3f7; text-decoration: none; }
nav.blut-nav a:hover, nav.blut-nav a:focus-visible { text-decoration: underline; }
nav.blut-nav .blut-nav-spacer { flex: 1; }
nav.blut-nav input { background: #1b2228; color: #cfd8dc; border: 1px solid #37474f; \
padding: 0.3em; min-width: 22em; width: auto; margin: 0; font: inherit; }
";

/// The token code every page's script starts with. It defines `token`, the
/// nav's input; a page reads `token.value` per request and may listen for
/// its `change` event to re-read at once.
///
/// It also takes the editor's launch token from the URL it was opened by
/// (`/plan#token=HEX`, docs/GUI.md §2 item 3): a fragment that starts with
/// `token=` is removed from the address bar and from this history entry at
/// once, and its value goes into the box when it is a launch token (64 hex
/// digits; anything else is dropped, so a link cannot plant another
/// principal's store token). A fragment that changes later (the launch URL
/// pasted into an open tab) is taken the same way, and the box's `change`
/// event tells the page.
pub(crate) const TOKEN_JS: &str = r##"// The bearer token: the nav's one box, kept in this page's memory only.
const token = document.getElementById("token");
// The editor's launch URL carries its token in the fragment, which is in no
// request line, referrer or access log. Move it into the box and clear it.
function takeLaunchToken() {
  if (!location.hash.startsWith("#token=")) return false;
  const value = location.hash.slice("#token=".length);
  history.replaceState(history.state, "", location.pathname + location.search);
  if (!/^[0-9A-Fa-f]{64}$/.test(value)) return false;
  token.value = value;
  return true;
}
takeLaunchToken();
window.addEventListener("hashchange", () => {
  if (takeLaunchToken()) token.dispatchEvent(new Event("change"));
});"##;

/// The scripts a page may run besides its own inline ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Scripts {
    /// Only the inline scripts, by hash.
    InlineOnly,
    /// Also scripts from this server and WebAssembly compilation: the
    /// dashboard's wasm-bindgen module and its wasm.
    SelfWasm,
}

/// A page with its nav filled in, and the policy that lets exactly it run.
#[derive(Debug, Clone)]
pub(crate) struct Page {
    html: String,
    csp: String,
}

impl Page {
    /// `template` with the nav, its style and the token code in their slots,
    /// and its content security policy.
    pub(crate) fn new(template: &str, scripts: Scripts) -> Self {
        let html = template
            .replacen(NAV_SLOT, NAV_HTML, 1)
            .replacen(NAV_CSS_SLOT, NAV_CSS, 1)
            .replacen(TOKEN_JS_SLOT, TOKEN_JS, 1);
        let csp = policy(&html, scripts);
        Self { html, csp }
    }

    /// The page.
    #[cfg(test)]
    pub(crate) fn html(&self) -> &str {
        &self.html
    }

    /// Its content security policy.
    #[cfg(test)]
    pub(crate) fn csp(&self) -> &str {
        &self.csp
    }

    /// The page as a response, with its policy and the same headers on every
    /// page.
    pub(crate) fn respond(&self) -> Response {
        (
            [
                (header::CONTENT_TYPE, "text/html; charset=utf-8"),
                (header::CONTENT_SECURITY_POLICY, self.csp.as_str()),
                (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
                (header::REFERRER_POLICY, "no-referrer"),
                (header::CACHE_CONTROL, "no-store"),
            ],
            self.html.clone(),
        )
            .into_response()
    }
}

/// The policy of `html`: each inline script and style sheet by hash, fetches
/// to this server only, and nothing else.
fn policy(html: &str, scripts: Scripts) -> String {
    let hashes = |tag: &str| -> String {
        inline_blocks(html, tag)
            .into_iter()
            .map(|body| format!(" 'sha256-{}'", base64(&Sha256::digest(body.as_bytes()))))
            .collect()
    };
    let extra = match scripts {
        Scripts::InlineOnly => "",
        Scripts::SelfWasm => " 'self' 'wasm-unsafe-eval'",
    };
    format!(
        "default-src 'none'; script-src{extra}{}; style-src{}; connect-src 'self'; \
         base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
        hashes("script"),
        hashes("style"),
    )
}

/// The text of every inline `<tag ...>...</tag>` block in `html`, in order.
/// A block with a `src` attribute has no inline text and is skipped.
pub(crate) fn inline_blocks<'a>(html: &'a str, tag: &str) -> Vec<&'a str> {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut out = Vec::new();
    let mut rest = html;
    while let Some(at) = rest.find(&open) {
        let after = &rest[at + open.len()..];
        // `<scripts>` or `<styles>` is another element.
        if !after.starts_with(['>', ' ', '\n', '\t']) {
            rest = after;
            continue;
        }
        let Some(gt) = after.find('>') else { break };
        let attrs = &after[..gt];
        let body_and_rest = &after[gt + 1..];
        let Some(end) = body_and_rest.find(&close) else {
            break;
        };
        if !attrs.contains("src=") {
            out.push(&body_and_rest[..end]);
        }
        rest = &body_and_rest[end + close.len()..];
    }
    out
}

/// Standard base64 with padding.
pub(crate) fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            chunk.get(1).copied().unwrap_or(0),
            chunk.get(2).copied().unwrap_or(0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(char::from(ALPHABET[((n >> (18 - 6 * i)) & 63) as usize]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_matches_known_vectors() {
        for (input, encoded) in [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(base64(input.as_bytes()), encoded, "{input:?}");
        }
        // SHA-256 of "abc", base64 (RFC 6234 vector).
        assert_eq!(
            base64(&Sha256::digest(b"abc")),
            "ungWv48Bz+pBQUDeXa4iI7ADYaOWF3qctBD/YfIAFa0="
        );
    }

    #[test]
    fn inline_blocks_skip_src_scripts_and_other_elements() {
        let html = "<style>a{}</style><scripts></scripts><script src=\"x.js\"></script>\
                    <script type=\"module\">one()</script><script>two()</script>";
        assert_eq!(inline_blocks(html, "script"), ["one()", "two()"]);
        assert_eq!(inline_blocks(html, "style"), ["a{}"]);
    }

    /// Run [`TOKEN_JS`] under node against a stub DOM: the page opened at
    /// `/plan?x=1` with fragment `hash`, then (when `later` is given) the
    /// fragment changed to `later`. Returns what the box, the address bar and
    /// the page saw.
    ///
    /// node is a test dependency of this crate (ubuntu CI images carry it).
    /// Without it the test fails, so a missing runtime is never a silent pass;
    /// set `BLUT_WEB_SKIP_JS=1` to skip it on a machine without node.
    fn run_token_js(hash: &str, later: Option<&str>) -> Option<serde_json::Value> {
        if std::env::var_os("BLUT_WEB_SKIP_JS").is_some() {
            eprintln!("BLUT_WEB_SKIP_JS is set: TOKEN_JS is not executed");
            return None;
        }
        let harness = format!(
            r#""use strict";
const seen = {{ replaced: [], changes: 0 }};
const listeners = {{}};
const box = {{
  value: "",
  dispatchEvent(e) {{ if (e.type === "change") seen.changes += 1; return true; }},
}};
globalThis.window = globalThis;
globalThis.addEventListener = (type, f) => {{ listeners[type] = f; }};
globalThis.Event = class {{ constructor(type) {{ this.type = type; }} }};
globalThis.document = {{ getElementById(id) {{ if (id !== "token") throw new Error(id); return box; }} }};
globalThis.location = {{ pathname: "/plan", search: "?x=1", hash: {hash} }};
globalThis.history = {{
  state: {{ kept: true }},
  replaceState(state, _title, url) {{
    if (!state || !state.kept) throw new Error("history state dropped");
    seen.replaced.push(url);
    location.hash = "";
  }},
}};
{token_js}
seen.first = {{ value: token.value, hash: location.hash }};
const later = {later};
if (later !== null) {{
  location.hash = later;
  listeners.hashchange();
}}
seen.last = {{ value: token.value, hash: location.hash }};
console.log(JSON.stringify(seen));
"#,
            hash = serde_json::json!(hash),
            later = serde_json::json!(later),
            token_js = TOKEN_JS,
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&harness)
            .output()
            .unwrap_or_else(|e| {
                panic!("node is needed to run TOKEN_JS ({e}); set BLUT_WEB_SKIP_JS=1 to skip")
            });
        assert!(
            out.status.success(),
            "node failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        Some(serde_json::from_slice(&out.stdout).expect("the harness prints JSON"))
    }

    #[test]
    fn token_js_moves_a_launch_token_from_the_fragment_into_the_box() {
        const HEX: &str = "00112233445566778899aabbccddeeff00112233445566778899AABBCCDDEEFF";
        let Some(seen) = run_token_js(&format!("#token={HEX}"), None) else {
            return;
        };
        assert_eq!(seen["first"]["value"], HEX);
        // The fragment is gone from the address bar and the history entry;
        // the path and query stay.
        assert_eq!(seen["replaced"], serde_json::json!(["/plan?x=1"]));
        assert_eq!(seen["first"]["hash"], "");
        assert_eq!(seen["changes"], 0, "nothing to re-read on first load");
    }

    #[test]
    fn token_js_clears_but_refuses_a_fragment_that_is_not_a_launch_token() {
        for bad in [
            "#token=",
            "#token=store-secret",
            "#token=00112233445566778899aabbccddeeff00112233445566778899aabbccddeef",
            "#token=00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff&x=1",
        ] {
            let Some(seen) = run_token_js(bad, None) else {
                return;
            };
            assert_eq!(seen["first"]["value"], "", "{bad}");
            assert_eq!(
                seen["replaced"],
                serde_json::json!(["/plan?x=1"]),
                "{bad} is still cleared"
            );
        }
    }

    #[test]
    fn token_js_leaves_other_fragments_alone() {
        let Some(seen) = run_token_js("#section-2", None) else {
            return;
        };
        assert_eq!(seen["replaced"], serde_json::json!([]));
        assert_eq!(seen["first"]["hash"], "#section-2");
        assert_eq!(seen["first"]["value"], "");
    }

    #[test]
    fn token_js_takes_a_launch_url_pasted_into_an_open_page() {
        const HEX: &str = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90";
        let Some(seen) = run_token_js("", Some(&format!("#token={HEX}"))) else {
            return;
        };
        assert_eq!(seen["first"]["value"], "");
        assert_eq!(seen["last"]["value"], HEX);
        assert_eq!(seen["last"]["hash"], "");
        assert_eq!(seen["changes"], 1, "the page is told to re-read");
    }

    #[test]
    fn a_page_gets_the_nav_and_a_policy_for_exactly_its_inline_code() {
        let page = Page::new(
            "<style>/*blut:nav-css*/</style><body><!--blut:nav--><script>//blut:token-js\nrun();</script>",
            Scripts::InlineOnly,
        );
        assert!(page.html().contains(NAV_HTML));
        assert!(page.html().contains(TOKEN_JS));
        assert!(page.html().contains("nav.blut-nav"));
        let script = inline_blocks(page.html(), "script")[0];
        let style = inline_blocks(page.html(), "style")[0];
        let hash = |s: &str| base64(&Sha256::digest(s.as_bytes()));
        assert_eq!(
            page.csp(),
            format!(
                "default-src 'none'; script-src 'sha256-{}'; style-src 'sha256-{}'; \
                 connect-src 'self'; base-uri 'none'; form-action 'none'; \
                 frame-ancestors 'none'",
                hash(script),
                hash(style)
            )
        );
        let app = Page::new("<script type=\"module\">x</script>", Scripts::SelfWasm);
        assert!(
            app.csp()
                .contains("script-src 'self' 'wasm-unsafe-eval' 'sha256-")
        );
    }
}
