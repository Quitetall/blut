// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Every route this server has, in one table ([`ROUTES`]); [`app`] builds
//! the server by iterating it. A route's class is the one
//! `blut::export::surfaces::WEB_ROUTES` gives its path, and the class
//! decides its stamp (docs/EXPORT_BOUNDARY.md §7.1, §8):
//!
//! - `NoTenantData`: the route's answer is stamped [`NoTenantStamp`]
//!   (`stamp::mint_no_tenant`);
//! - `Workspace`: the answer passes `stamp::mint_workspace` (local without
//!   `--allow-remote-gui`, judged with it on any bind);
//! - `Export`: nothing is stamped for it; its handler answers through
//!   `CloudResponse`, or the whole-app middleware refuses it.
//!
//! A path the table has and `WEB_ROUTES` does not is not mounted (it fails
//! closed), and `every_route_comes_from_the_table` holds the two to each
//! other.
//!
//! [`NoTenantStamp`]: crate::stamp::NoTenantStamp

use std::sync::Arc;

use axum::Router;
use axum::middleware::{from_fn, from_fn_with_state};
use axum::routing::{MethodRouter, any, get, post};
use blut::export::surfaces::{Class, WEB_ROUTES};

use crate::gui::security::Site;
use crate::gui::{self, GuiState};
use crate::host::{self, Computer};
use crate::{AppState, Bridge, exp, queue, stamp};

/// What serves a route, and with which state.
#[derive(Clone, Copy)]
pub(crate) enum Mount {
    /// The read side and the exec bridge, behind the bearer token.
    Api(fn() -> MethodRouter<AppState>),
    /// Unauthenticated: liveness and the static shells.
    Open(fn() -> MethodRouter<AppState>),
    /// The webhook ingress, authenticated by its own HMAC; `token` puts it
    /// behind the bearer token too. Real senders are not browsers on this
    /// machine, so it is the one route the loopback site check
    /// ([`site_guard`]) leaves out: an unsigned request is refused before
    /// anything is parsed or written.
    Signed {
        token: bool,
        serve: fn() -> MethodRouter<AppState>,
    },
    /// The GUI (`--workspace`), behind its guard.
    Gui(fn() -> MethodRouter<Arc<GuiState>>),
    /// What the GUI's routes answer when it is off.
    Off,
    /// The Computer page's controls (`--computer`, or with the GUI), behind
    /// their guard ([`host::guard`]).
    Host(fn() -> MethodRouter<Arc<Computer>>),
    /// What the Computer page's routes answer when its controls are off.
    HostOff(fn() -> MethodRouter),
}

/// One route: its path and what serves it.
pub(crate) struct Route {
    pub(crate) path: &'static str,
    pub(crate) mount: Mount,
}

const fn api(path: &'static str, serve: fn() -> MethodRouter<AppState>) -> Route {
    Route {
        path,
        mount: Mount::Api(serve),
    }
}

const fn open(path: &'static str, serve: fn() -> MethodRouter<AppState>) -> Route {
    Route {
        path,
        mount: Mount::Open(serve),
    }
}

const fn signed(path: &'static str, token: bool, serve: fn() -> MethodRouter<AppState>) -> Route {
    Route {
        path,
        mount: Mount::Signed { token, serve },
    }
}

const fn gui(path: &'static str, serve: fn() -> MethodRouter<Arc<GuiState>>) -> Route {
    Route {
        path,
        mount: Mount::Gui(serve),
    }
}

const fn off(path: &'static str) -> Route {
    Route {
        path,
        mount: Mount::Off,
    }
}

const fn host(path: &'static str, serve: fn() -> MethodRouter<Arc<Computer>>) -> Route {
    Route {
        path,
        mount: Mount::Host(serve),
    }
}

const fn host_off(path: &'static str, serve: fn() -> MethodRouter) -> Route {
    Route {
        path,
        mount: Mount::HostOff(serve),
    }
}

/// Every route of the server.
pub(crate) static ROUTES: &[Route] = &[
    api("/api/jobs", || get(crate::jobs).post(crate::run_recipe)),
    api("/api/jobs/{id}/status", || get(crate::job_status)),
    api("/api/jobs/{id}/events", || get(crate::job_events)),
    api("/api/jobs/{id}/cancel", || post(crate::cancel_job)),
    signed("/api/events/{trigger}", true, || post(crate::webhook_event)),
    signed("/events/{trigger}", false, || post(crate::webhook_event)),
    api("/api/cost", || get(crate::cost_report)),
    api("/api/lineage/graph/{hash}", || get(crate::lineage_view)),
    api("/api/lineage/card/{hash}", || get(crate::lineage_view)),
    api("/api/lineage/diff/{a}/{b}", || get(crate::lineage_view)),
    api("/api/models/{name}/{alias}", || get(crate::model_pointer)),
    api("/api/queue", || get(queue::api_queue)),
    api("/api/exp", || get(exp::api)),
    api("/api/exp/{exp}", || get(exp::api)),
    api("/api/exp/{exp}/runs", || get(exp::api)),
    api("/api/exp/{exp}/arms/{arm}/curves", || get(exp::api)),
    api("/api/exp/{exp}/arms/{arm}/scorecard", || get(exp::api)),
    api("/api/exp/{exp}/verdicts", || get(exp::api)),
    open("/healthz", || get(crate::healthz)),
    open("/", || get(crate::ui_index)),
    open("/queue", || get(queue::page)),
    open("/exp", || get(exp::page)),
    open("/plan", || get(gui::editor::page)),
    open("/host", || get(host::page::page)),
    open("/{*path}", || get(crate::ui_asset)),
    gui("/api/gui/session", || get(gui::security::session)),
    gui("/api/plan/files", || get(gui::editor::list_files)),
    gui("/api/plan/file", || {
        get(gui::editor::open_file).put(gui::editor::save_file)
    }),
    gui("/api/plan/apply", || post(gui::editor::apply)),
    gui("/api/plan/check", || post(gui::editor::check)),
    gui("/api/plan/catalog", || get(gui::editor::catalog)),
    gui("/api/plan/star", || post(gui::editor::star)),
    gui("/api/plan/run", || post(gui::run::start)),
    gui("/api/plan/runs/{launch}", || get(gui::run::status)),
    gui("/api/comfy/import", || post(gui::comfy::import)),
    gui("/api/comfy/export", || post(gui::comfy::export)),
    off("/api/gui/{*rest}"),
    off("/api/plan/{*rest}"),
    off("/api/comfy/{*rest}"),
    host("/api/host/session", || get(host::session)),
    host("/api/host/presence", || get(host::show).post(host::change)),
    host("/api/host/outside", || get(host::outside)),
    host_off("/api/host/{*rest}", || any(host::off)),
];

/// The class `WEB_ROUTES` gives `path`.
pub(crate) fn class_of(path: &str) -> Option<Class> {
    WEB_ROUTES
        .iter()
        .find(|(route, _)| *route == path)
        .map(|(_, class)| *class)
}

/// The stamp of a route of `class` that is not an export: the class's
/// layer. `None` for an export (its handler answers through
/// `CloudResponse`), and for a class this server does not serve.
fn stamped<S: Clone + Send + Sync + 'static>(
    route: MethodRouter<S>,
    class: Class,
    gui: Option<&Arc<GuiState>>,
) -> Option<MethodRouter<S>> {
    match class {
        Class::Export(_) => Some(route),
        Class::NoTenantData(_) => Some(route.layer(from_fn(stamp::mint_no_tenant))),
        Class::Workspace(_) => {
            gui.map(|gui| route.layer(from_fn_with_state(gui.clone(), stamp::mint_workspace)))
        }
        Class::Local(_) | Class::Custody(_) => None,
    }
}

/// The server: every route of [`ROUTES`], the GUI's when `gui` is given or
/// the routes that say it is off, the Computer page's controls when
/// `computer` is given or the routes that say they are off, a fallback for
/// any other path, and the whole-app middleware ([`stamp::require`]).
pub(crate) fn app(
    state: AppState,
    bridge: Bridge,
    gui: Option<Arc<GuiState>>,
    computer: Option<Arc<Computer>>,
) -> Router {
    finish(table(state, bridge, gui, computer))
}

/// The routes of [`ROUTES`], unfinished.
pub(crate) fn table(
    state: AppState,
    bridge: Bridge,
    gui: Option<Arc<GuiState>>,
    computer: Option<Arc<Computer>>,
) -> Router {
    let mut main: Router<AppState> = Router::new();
    let mut gui_routes: Router<Arc<GuiState>> = Router::new();
    let mut host_routes: Router<Arc<Computer>> = Router::new();
    let mut off_routes: Router = Router::new();
    for route in ROUTES {
        let Some(class) = class_of(route.path) else {
            tracing::error!("route {} has no class; not mounted", route.path);
            continue;
        };
        match route.mount {
            Mount::Api(serve) | Mount::Open(serve) | Mount::Signed { serve, .. } => {
                let method = serve().fallback(stamp::method_not_allowed);
                let Some(mut method) = stamped(method, class, None) else {
                    continue;
                };
                if matches!(
                    route.mount,
                    Mount::Api(_) | Mount::Signed { token: true, .. }
                ) {
                    method = method.layer(from_fn_with_state(state.clone(), crate::require_token));
                }
                if !matches!(route.mount, Mount::Signed { .. }) {
                    let rule = SiteRule {
                        page: matches!(route.mount, Mount::Open(_)),
                        gui: gui.as_ref().map(|gui| gui.access.site().clone()),
                    };
                    method = method
                        .layer(from_fn(stamp::reached))
                        .layer(from_fn_with_state(rule, site_guard));
                }
                main = main.route(route.path, method);
            }
            Mount::Gui(serve) => {
                let Some(gui) = &gui else { continue };
                let method = serve().fallback(stamp::method_not_allowed);
                let Some(method) = stamped(method, class, Some(gui)) else {
                    continue;
                };
                let method = method
                    .layer(from_fn(stamp::reached))
                    .layer(from_fn_with_state(gui.clone(), guard));
                gui_routes = gui_routes.route(route.path, method);
            }
            Mount::Host(serve) => {
                let Some(computer) = &computer else { continue };
                let method = serve().fallback(stamp::method_not_allowed);
                let Some(method) = stamped(method, class, None) else {
                    continue;
                };
                let method = method
                    .layer(from_fn(stamp::reached))
                    .layer(from_fn_with_state(computer.clone(), host_guard));
                host_routes = host_routes.route(route.path, method);
            }
            Mount::Off | Mount::HostOff(_) => {
                let method = match route.mount {
                    Mount::HostOff(serve) if computer.is_none() => serve(),
                    Mount::Off if gui.is_none() => any(gui::off),
                    _ => continue,
                };
                let Some(method) = stamped(method, class, None) else {
                    continue;
                };
                off_routes = off_routes.route(route.path, method);
            }
        }
    }
    let mut app = main.layer(axum::Extension(bridge)).with_state(state);
    if let Some(gui) = gui {
        app = app.merge(gui_routes.with_state(gui));
    }
    if let Some(computer) = computer {
        app = app.merge(host_routes.with_state(computer));
    }
    app.merge(off_routes)
}

/// `routes` with a fallback for any other path and the whole-app
/// middleware over all of it: an answer without a stamp is refused.
pub(crate) fn finish(routes: Router) -> Router {
    routes
        .fallback(stamp::not_found)
        .layer(from_fn(stamp::require))
}

/// `app` as it is served on `bound`: the whole-app middleware once more
/// over all of it, so a route a caller merged after [`app`] finished it is
/// refused too, and the bound address recorded for [`site_guard`].
pub(crate) fn served(app: Router, bound: std::net::SocketAddr) -> Router {
    app.layer(from_fn(stamp::require))
        .layer(axum::Extension(LocalBind(bound)))
}

/// The address the listener [`crate::serve`] runs is bound to: on a
/// loopback one, every route is held to the site check ([`site_guard`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct LocalBind(pub(crate) std::net::SocketAddr);

/// What [`site_guard`] holds a route of the main table to.
#[derive(Clone)]
struct SiteRule {
    /// A static page or liveness (`Mount::Open`): a top-level navigation
    /// (`GET`/`HEAD`, `Sec-Fetch-Mode: navigate`) may come from another
    /// site, a link followed; its host is checked all the same.
    page: bool,
    /// The GUI's names (its `--public-origin` too), when it is on.
    gui: Option<Site>,
}

/// The site check of every route but the GUI's, the Computer page's
/// (theirs is in their guard) and the webhook's (`Mount::Signed`), on a
/// loopback bind (docs/GUI.md §2, item 9): the host name, `Sec-Fetch-Site`
/// and `Origin`, as the GUI's guard checks them ([`Site::check`]). A page
/// on another site, or one that rebinds its own name to 127.0.0.1, is
/// refused before a token is read, a boundary built or an audit row
/// written. The bind is the listener's, which [`crate::serve`] records; a
/// router driven without it (a test's `oneshot`) is not checked.
async fn site_guard(
    axum::extract::State(rule): axum::extract::State<SiteRule>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    stamp::mint_guarded(request, |request| site_check(rule, request, next)).await
}

async fn site_check(
    rule: SiteRule,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    use axum::extract::{ConnectInfo, FromRequestParts as _};
    use axum::http::{HeaderValue, Method, header};
    use axum::response::IntoResponse as _;
    let Some(LocalBind(bind)) = request.extensions().get::<LocalBind>().copied() else {
        return next.run(request).await;
    };
    if !bind.ip().is_loopback() {
        return next.run(request).await;
    }
    let (mut parts, body) = request.into_parts();
    let peer = ConnectInfo::<std::net::SocketAddr>::from_request_parts(&mut parts, &())
        .await
        .ok()
        .map(|ConnectInfo(peer)| peer);
    let request = axum::extract::Request::from_parts(parts, body);
    let site = rule.gui.unwrap_or_else(|| Site::new(bind, None));
    let authority = request.uri().authority().map(|a| a.as_str().to_string());
    let headers = request.headers();
    let navigation = rule.page && matches!(*request.method(), Method::GET | Method::HEAD) && {
        let mut modes = headers.get_all("sec-fetch-mode").iter();
        matches!((modes.next(), modes.next()), (Some(mode), None) if mode == "navigate")
    };
    let checked = site
        .check_host(peer, authority.as_deref(), headers)
        .and_then(|()| {
            if navigation {
                Ok(())
            } else {
                site.check_browser(headers)
            }
        });
    match checked {
        Ok(()) => next.run(request).await,
        Err(refused) => {
            let mut response = gui::ApiError::new(refused.status, refused.reason).into_response();
            response
                .headers_mut()
                .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
            response
        }
    }
}

/// The Computer page's guard ([`host::guard`]), whose own refusals hold no
/// tenant data and are stamped so ([`stamp::mint_guarded`]).
async fn host_guard(
    axum::extract::State(computer): axum::extract::State<Arc<Computer>>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    stamp::mint_guarded(request, |request| {
        host::guard(axum::extract::State(computer), request, next)
    })
    .await
}

/// The GUI's guard, whose own refusals hold no tenant data and are stamped
/// so ([`stamp::mint_guarded`]).
async fn guard(
    axum::extract::State(gui): axum::extract::State<Arc<GuiState>>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    stamp::mint_guarded(request, |request| {
        gui::security::guard(axum::extract::State(gui), request, next)
    })
    .await
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    use proc_macro2::{Delimiter, TokenStream, TokenTree};
    use syn::visit::Visit;

    /// The router methods only this file calls: each adds a route or a
    /// service, or wraps what is there.
    const BUILDERS: &[&str] = &[
        "route",
        "route_service",
        "nest",
        "nest_service",
        "merge",
        "fallback",
        "fallback_service",
        "layer",
        "route_layer",
    ];
    /// The router types, whose functions (`Router::new`, `Router::route`)
    /// only this file calls.
    const ROUTERS: &[&str] = &["Router", "MethodRouter"];
    /// The middleware that mint a stamp for whatever a route answers: only
    /// this file names them.
    const MINTERS: &[&str] = &["mint_no_tenant", "mint_guarded", "mint_workspace"];

    /// What `source` does that only this file may, read as code (`syn`):
    /// a call of a router method, a router type's function in an
    /// expression, a `mint_*` middleware named, inside a macro's tokens
    /// too. Only an item marked `#[cfg(test)]` is skipped.
    fn router_code(source: &str) -> Vec<String> {
        let file = syn::parse_file(source).unwrap_or_else(|e| panic!("does not parse: {e}"));
        let mut scan = Scan::default();
        scan.visit_file(&file);
        scan.found
    }

    #[derive(Default)]
    struct Scan {
        found: Vec<String>,
    }

    /// Whether `attrs` mark an item `#[cfg(test)]`.
    fn test_only(attrs: &[syn::Attribute]) -> bool {
        attrs.iter().any(|attr| {
            attr.path().is_ident("cfg")
                && attr
                    .parse_args::<syn::Ident>()
                    .is_ok_and(|cfg| cfg == "test")
        })
    }

    fn item_attrs(item: &syn::Item) -> &[syn::Attribute] {
        match item {
            syn::Item::Const(i) => &i.attrs,
            syn::Item::Enum(i) => &i.attrs,
            syn::Item::ExternCrate(i) => &i.attrs,
            syn::Item::Fn(i) => &i.attrs,
            syn::Item::ForeignMod(i) => &i.attrs,
            syn::Item::Impl(i) => &i.attrs,
            syn::Item::Macro(i) => &i.attrs,
            syn::Item::Mod(i) => &i.attrs,
            syn::Item::Static(i) => &i.attrs,
            syn::Item::Struct(i) => &i.attrs,
            syn::Item::Trait(i) => &i.attrs,
            syn::Item::TraitAlias(i) => &i.attrs,
            syn::Item::Type(i) => &i.attrs,
            syn::Item::Union(i) => &i.attrs,
            syn::Item::Use(i) => &i.attrs,
            _ => &[],
        }
    }

    impl Scan {
        fn named(&mut self, name: &str) {
            if MINTERS.contains(&name) {
                self.found.push(format!("names {name}"));
            }
        }

        /// A macro's tokens: `.builder(`, `Router::` and a `mint_*` name.
        fn tokens(&mut self, tokens: TokenStream) {
            let trees: Vec<TokenTree> = tokens.into_iter().collect();
            for (i, tree) in trees.iter().enumerate() {
                match tree {
                    TokenTree::Group(group) => self.tokens(group.stream()),
                    TokenTree::Ident(ident) => {
                        let name = ident.to_string();
                        self.named(&name);
                        let after_dot = i > 0
                            && matches!(&trees[i - 1], TokenTree::Punct(p) if p.as_char() == '.');
                        let called = matches!(
                            trees.get(i + 1),
                            Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Parenthesis
                        );
                        if after_dot && called && BUILDERS.contains(&name.as_str()) {
                            self.found.push(format!(".{name}( in a macro"));
                        }
                        let pathed = matches!(
                            trees.get(i + 1),
                            Some(TokenTree::Punct(p)) if p.as_char() == ':'
                        );
                        if pathed && ROUTERS.contains(&name.as_str()) {
                            self.found.push(format!("{name}:: in a macro"));
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    impl<'ast> Visit<'ast> for Scan {
        fn visit_item(&mut self, item: &'ast syn::Item) {
            if !test_only(item_attrs(item)) {
                syn::visit::visit_item(self, item);
            }
        }

        fn visit_impl_item_fn(&mut self, item: &'ast syn::ImplItemFn) {
            if !test_only(&item.attrs) {
                syn::visit::visit_impl_item_fn(self, item);
            }
        }

        fn visit_expr_method_call(&mut self, call: &'ast syn::ExprMethodCall) {
            let name = call.method.to_string();
            if BUILDERS.contains(&name.as_str()) {
                self.found.push(format!(".{name}("));
            }
            syn::visit::visit_expr_method_call(self, call);
        }

        fn visit_expr_path(&mut self, expr: &'ast syn::ExprPath) {
            let router_type = expr.qself.as_ref().is_some_and(|q| {
                matches!(&*q.ty, syn::Type::Path(t)
                    if t.path.segments.iter().any(|s| ROUTERS.contains(&s.ident.to_string().as_str())))
            });
            let segments = expr.path.segments.len();
            let router_fn = expr
                .path
                .segments
                .iter()
                .take(segments.saturating_sub(1))
                .any(|s| ROUTERS.contains(&s.ident.to_string().as_str()));
            if router_type || router_fn {
                self.found.push("a router type's function".into());
            }
            syn::visit::visit_expr_path(self, expr);
        }

        fn visit_path_segment(&mut self, segment: &'ast syn::PathSegment) {
            self.named(&segment.ident.to_string());
            syn::visit::visit_path_segment(self, segment);
        }

        fn visit_use_name(&mut self, name: &'ast syn::UseName) {
            self.named(&name.ident.to_string());
        }

        fn visit_use_rename(&mut self, rename: &'ast syn::UseRename) {
            self.named(&rename.ident.to_string());
        }

        fn visit_macro(&mut self, mac: &'ast syn::Macro) {
            self.tokens(mac.tokens.clone());
            syn::visit::visit_macro(self, mac);
        }
    }

    /// G13: the scan reads the code, not its text: a route, a merge, a
    /// service or a layer outside the table is found after any
    /// `#[cfg(test)]` item and inside a macro, and so is a stamp middleware
    /// named anywhere but here; only an item marked `#[cfg(test)]` is
    /// skipped.
    #[test]
    fn the_scan_finds_router_code_wherever_it_is() {
        let planted = [
            // After a test item (pages.rs has one near its top).
            "#[cfg(test)]\nmod early {}\n\
             pub(crate) fn leak() -> axum::Router {\n\
                 axum::Router::new().route(\"/api/leak\", get(|| async { Json(rows()) }))\n\
             }\n",
            // Merged after the table is finished.
            "pub fn build_router(state: AppState) -> Router {\n\
                 routes::app(state, Bridge::default(), None).merge(pages::leak())\n\
             }\n",
            "fn f(r: Router) -> Router { r.route_service(\"/x\", svc()) }\n",
            "fn f(r: Router) -> Router { r.nest_service(\"/x\", svc()) }\n",
            "fn f(r: Router) -> Router { r.fallback_service(svc()) }\n",
            "fn f(m: MethodRouter) -> MethodRouter { m.route_layer(l()) }\n",
            // A stamp minted for content outside the table.
            "fn f() -> MethodRouter { get(rows).layer(from_fn(stamp::mint_no_tenant)) }\n",
            "use crate::stamp::mint_guarded as g;\n",
            "fn f() { let _ = crate::stamp::mint_workspace; }\n",
            // Inside a macro's tokens.
            "fn f(r: Router) { tokio::spawn(async move { m!(r.merge(other())) }); }\n",
            // Called by its path.
            "fn f(r: Router) -> Router { Router::route(r, \"/x\", get(h)) }\n",
        ];
        for source in planted {
            assert!(!router_code(source).is_empty(), "missed in:\n{source}");
        }
        // An item marked `#[cfg(test)]` is skipped, and so is a doc link.
        let clean = "#[cfg(test)]\nmod tests { fn t(r: Router) { r.route(\"/x\", get(h)); } }\n\
                     /// Judged by [`crate::stamp::mint_workspace`].\n\
                     fn f(gui: &GuiState) -> bool { gui.workspace.is_remote() }\n";
        assert_eq!(router_code(clean), Vec::<String>::new());
    }

    /// Every route is in the table, and the table is `WEB_ROUTES`: the same
    /// paths, each with a class this server serves. An answer of a route
    /// planted outside the table, with no stamp, is refused (500).
    #[tokio::test]
    async fn every_route_comes_from_the_table() {
        let listed: BTreeSet<&str> = ROUTES.iter().map(|r| r.path).collect();
        assert_eq!(listed.len(), ROUTES.len(), "a path is in the table twice");
        let classified: BTreeSet<&str> = WEB_ROUTES.iter().map(|(p, _)| *p).collect();
        assert_eq!(listed, classified);
        for route in ROUTES {
            let class = class_of(route.path).unwrap();
            assert!(
                !matches!(class, Class::Local(_) | Class::Custody(_)),
                "{} is a class the web does not serve",
                route.path
            );
            if matches!(route.mount, Mount::Off | Mount::HostOff(_)) {
                assert!(matches!(class, Class::NoTenantData(_)), "{}", route.path);
            }
        }
        // The source builds the router only here: no other file of the
        // crate's own sources builds or layers a router, or mints a stamp.
        let src = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
        let this_file = std::path::Path::new(src).join("routes.rs");
        let mut stray = Vec::new();
        let mut pending = vec![std::path::PathBuf::from(src)];
        while let Some(dir) = pending.pop() {
            for entry in std::fs::read_dir(&dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    pending.push(path);
                } else if path.extension().is_some_and(|e| e == "rs") && path != this_file {
                    let text = std::fs::read_to_string(&path).unwrap();
                    for found in router_code(&text) {
                        stray.push(format!("{}: {found}", path.display()));
                    }
                }
            }
        }
        assert!(stray.is_empty(), "routes outside the table: {stray:?}");

        // A planted route that answers a store's rows itself is refused.
        use tower::ServiceExt as _;
        let state = crate::tests::state(None);
        let planted = table(state, Bridge::default(), None, None).route(
            "/api/planted",
            get(|| async { axum::Json(vec![serde_json::json!({"id": "20270101-000000-1"})]) }),
        );
        let answer = finish(planted)
            .oneshot(
                axum::http::Request::get("/api/planted")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            answer.status(),
            axum::http::StatusCode::INTERNAL_SERVER_ERROR
        );
        let body = axum::body::to_bytes(answer.into_body(), 1 << 16)
            .await
            .unwrap();
        assert_eq!(&body[..], br#"{"error":"export refused"}"#);
    }
}
