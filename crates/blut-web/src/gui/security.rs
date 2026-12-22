// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Who may use the GUI routes, and from where (docs/GUI.md §2). Owned by
//! package gui-run; the guard is in place from the seam so that every GUI
//! route is protected from its first commit.
//!
//! Every request to a GUI route passes [`guard`], in this order:
//!
//! 1. **Host.** The `Host` header (or the request's authority) must be one
//!    of the names this server answers to: the loopback names of the port it
//!    is bound to, plus the `--public-origin` when remote use is turned on.
//!    A page that rebinds its own DNS name to 127.0.0.1 sends its own name
//!    and is refused before anything else is looked at.
//! 2. **Fetch metadata.** A browser's `Sec-Fetch-Site` must be
//!    `same-origin` or `none`. Another site, or another port on localhost
//!    (`same-site`), is refused.
//! 3. **Origin.** When an `Origin` header is sent it must be one of this
//!    server's own origins. Without one (curl, a script) the token alone
//!    decides: nothing here is authorized by an ambient credential such as a
//!    cookie, so a request a browser makes on another site's behalf carries
//!    no credential to abuse.
//! 4. **Token.** `Authorization: Bearer <token>`: the per-launch token, which
//!    acts as the local operator (`gui-launch`, role operator, tenant
//!    `default`), or a token of the ADR-0095 store, which acts as its own
//!    principal. Anything else is a 401. The token is never read from a
//!    query string or a cookie.
//!
//! Each of these headers must come once: a second `Host`, `Sec-Fetch-Site`,
//! `Origin` or `Authorization` is refused, never resolved by picking one, and
//! a `Host` header must agree with the request's authority when both are
//! sent. Every answer, admitted or not, is `Cache-Control: no-store` and
//! `X-Content-Type-Options: nosniff`, and none carries a CORS header.
//!
//! Each route then authorizes its own action with [`enforce`] (a write is
//! `plan_edit`, a run is `run`), so every allow and deny is audited before
//! anything happens.
//!
//! The start-up refusals ([`Access::new`]) are checked twice: by `main`
//! against the requested address before anything listens, so a refused bind
//! never binds, and by [`GuiState::new`](super::GuiState::new) against the
//! bound one.
//!
//! The launch token is 32 bytes from the operating system's random source,
//! made when the server starts and never stored except in the URL file
//! [`announce`] writes (mode 0600). It is compared in constant time.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use blut::rbac::{Principal, Role, TokenStore};

use super::{ApiError, GuiState};

/// The principal of the launch token in audit rows.
pub const LAUNCH_PRINCIPAL: &str = "gui-launch";

/// The per-launch token.
#[derive(Clone)]
pub struct LaunchToken([u8; 32]);

impl std::fmt::Debug for LaunchToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LaunchToken(<redacted>)")
    }
}

impl LaunchToken {
    /// A fresh token from the operating system's random source.
    pub fn generate() -> std::io::Result<Self> {
        let mut bytes = [0u8; 32];
        getrandom::getrandom(&mut bytes).map_err(std::io::Error::other)?;
        Ok(Self(bytes))
    }

    /// The token whose hex form is `hex` (64 hex digits). For tests and for a
    /// caller that keeps a token across restarts on purpose.
    pub fn from_hex(hex: &str) -> Option<Self> {
        let mut bytes = [0u8; 32];
        (hex.len() == 64 && faster_hex::hex_decode(hex.as_bytes(), &mut bytes).is_ok())
            .then_some(Self(bytes))
    }

    /// The hex form, as it goes into the launch URL.
    pub fn hex(&self) -> String {
        faster_hex::hex_string(&self.0)
    }

    /// Whether `presented` is this token, in time that does not depend on
    /// where they differ.
    pub fn matches(&self, presented: &str) -> bool {
        let mut bytes = [0u8; 32];
        if presented.len() != 64
            || faster_hex::hex_decode(presented.as_bytes(), &mut bytes).is_err()
        {
            return false;
        }
        self.0
            .iter()
            .zip(bytes.iter())
            .fold(0u8, |acc, (a, b)| acc | (a ^ b))
            == 0
    }
}

/// How the server was started, as far as access goes.
#[derive(Debug, Clone)]
pub struct AccessConfig {
    /// The address the listener is bound to (after binding, so a port 0
    /// request has its real port).
    pub bind: SocketAddr,
    /// `--allow-remote-gui`: the GUI may be used from another machine.
    pub allow_remote: bool,
    /// `--public-origin`: the `https://host[:port]` browsers use to reach
    /// this server through a TLS proxy.
    pub public_origin: Option<String>,
}

/// Why the guard refused a request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refused {
    pub status: StatusCode,
    pub reason: &'static str,
}

impl Refused {
    fn new(status: StatusCode, reason: &'static str) -> Self {
        Self { status, reason }
    }
}

/// The names, origins and credentials the GUI accepts.
#[derive(Debug)]
pub struct Access {
    token: LaunchToken,
    hosts: Vec<String>,
    origins: Vec<String>,
    launch_base: String,
    store: Option<Arc<TokenStore>>,
}

/// The authority of an `https://host[:port]` origin, lower-cased, without a
/// trailing slash. `None` for anything else.
fn https_authority(origin: &str) -> Option<String> {
    let rest = origin.strip_prefix("https://")?;
    let rest = rest.strip_suffix('/').unwrap_or(rest);
    let bad = |c: char| c.is_whitespace() || c.is_control() || "/?#@\\".contains(c);
    (!rest.is_empty() && !rest.starts_with(':') && !rest.chars().any(bad))
        .then(|| rest.to_ascii_lowercase())
}

impl Access {
    /// The access rules for a server started with `cfg`. Refuses (with the
    /// reason, for the operator) every combination docs/GUI.md §2 (item 7) does not
    /// allow:
    ///
    /// - a bind address that is not loopback without `--allow-remote-gui`;
    /// - `--allow-remote-gui` without a token store, or without an `https`
    ///   `--public-origin`;
    /// - `--public-origin` without `--allow-remote-gui`.
    pub fn new(
        cfg: &AccessConfig,
        store: Option<Arc<TokenStore>>,
        token: LaunchToken,
    ) -> Result<Self, String> {
        let ip = cfg.bind.ip();
        let port = cfg.bind.port();
        if cfg.public_origin.is_some() && !cfg.allow_remote {
            return Err("--public-origin needs --allow-remote-gui".into());
        }
        if !ip.is_loopback() && !cfg.allow_remote {
            return Err(format!(
                "refusing to serve the editor on {}: it can write files and start runs. \
                 Bind a loopback address, or pass --allow-remote-gui with a token store and \
                 an https --public-origin (docs/GUI.md §2, item 7)",
                cfg.bind
            ));
        }
        let public = if cfg.allow_remote {
            if store.is_none() {
                return Err("--allow-remote-gui needs a token store (--tokens)".into());
            }
            let origin = cfg
                .public_origin
                .as_deref()
                .ok_or("--allow-remote-gui needs --public-origin https://HOST[:PORT]")?;
            Some(https_authority(origin).ok_or(
                "--public-origin must be https://HOST[:PORT]: the GUI is reached from \
                 another machine only through TLS",
            )?)
        } else {
            None
        };

        let mut hosts = Vec::new();
        let with_port = |host: &str| -> Vec<String> {
            let mut forms = vec![format!("{host}:{port}")];
            if port == 80 {
                forms.push(host.to_string());
            }
            forms
        };
        if ip.is_loopback() || ip.is_unspecified() {
            let numeric = match ip {
                std::net::IpAddr::V4(v4) if v4.is_loopback() => v4.to_string(),
                std::net::IpAddr::V6(v6) if v6.is_loopback() => format!("[{v6}]"),
                std::net::IpAddr::V6(_) => "[::1]".to_string(),
                std::net::IpAddr::V4(_) => "127.0.0.1".to_string(),
            };
            hosts.extend(with_port(&numeric));
            hosts.extend(with_port("localhost"));
        }
        let mut origins: Vec<String> = hosts.iter().map(|h| format!("http://{h}")).collect();
        let launch_base = match &public {
            Some(authority) => {
                hosts.push(authority.clone());
                if !authority.contains(':') {
                    hosts.push(format!("{authority}:443"));
                }
                origins.push(format!("https://{authority}"));
                format!("https://{authority}")
            }
            None => origins
                .first()
                .cloned()
                .ok_or("no loopback name to reach the editor by")?,
        };
        Ok(Self {
            token,
            hosts,
            origins,
            launch_base,
            store,
        })
    }

    /// The launch token.
    pub fn token(&self) -> &LaunchToken {
        &self.token
    }

    /// The URL that opens the editor with the launch token in its fragment
    /// (a fragment is never sent to a server, so it is in no request line,
    /// referrer or access log).
    pub fn launch_url(&self) -> String {
        format!("{}/plan#token={}", self.launch_base, self.token.hex())
    }

    /// The `Host` values accepted.
    pub fn hosts(&self) -> &[String] {
        &self.hosts
    }

    /// The `Origin` values accepted.
    pub fn origins(&self) -> &[String] {
        &self.origins
    }

    /// Admit a request to a GUI route, or say why not. See the module
    /// documentation for the order of the checks.
    ///
    /// A header the checks read must appear at most once: two `Host`,
    /// `Origin`, `Sec-Fetch-Site` or `Authorization` headers are refused
    /// rather than resolved by picking one. A request that names its host
    /// twice (a `Host` header and an absolute-form or HTTP/2 authority) must
    /// name the same one, and a `Host` that is not visible ASCII is refused,
    /// never replaced by the authority.
    pub fn admit(
        &self,
        authority: Option<&str>,
        headers: &HeaderMap,
    ) -> Result<Principal, Refused> {
        let wrong_host = || {
            Refused::new(
                StatusCode::FORBIDDEN,
                "this server does not answer to that host name",
            )
        };
        let host = match one(headers, header::HOST).map_err(|()| wrong_host())? {
            Some(value) => {
                let host = value.to_str().map_err(|_| wrong_host())?;
                if authority.is_some_and(|a| !a.eq_ignore_ascii_case(host)) {
                    return Err(wrong_host());
                }
                Some(host)
            }
            None => authority,
        }
        .map(str::to_ascii_lowercase);
        if !host.is_some_and(|h| self.hosts.contains(&h)) {
            return Err(wrong_host());
        }
        let cross_site = || Refused::new(StatusCode::FORBIDDEN, "cross-site requests are refused");
        if let Some(site) = one(headers, "sec-fetch-site").map_err(|()| cross_site())?
            && !matches!(site.to_str(), Ok("same-origin" | "none"))
        {
            return Err(cross_site());
        }
        let foreign = || {
            Refused::new(
                StatusCode::FORBIDDEN,
                "requests from another origin are refused",
            )
        };
        if let Some(origin) = one(headers, header::ORIGIN).map_err(|()| foreign())? {
            let ok = origin
                .to_str()
                .is_ok_and(|o| self.origins.contains(&o.to_ascii_lowercase()));
            if !ok {
                return Err(foreign());
            }
        }
        let presented = one(headers, header::AUTHORIZATION)
            .map_err(|()| {
                Refused::new(
                    StatusCode::UNAUTHORIZED,
                    "send one Authorization header, not several",
                )
            })?
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "));
        let Some(presented) = presented else {
            return Err(Refused::new(
                StatusCode::UNAUTHORIZED,
                "the editor needs its launch token or a store token",
            ));
        };
        if self.token.matches(presented) {
            return Ok(Principal {
                token_id: LAUNCH_PRINCIPAL.to_string(),
                role: Role::Operator,
                tenant: blut::tenant::Tenant::default(),
            });
        }
        if let Some(principal) = self.store.as_ref().and_then(|s| s.resolve(presented)) {
            return Ok(principal);
        }
        Err(Refused::new(
            StatusCode::UNAUTHORIZED,
            "unknown bearer token",
        ))
    }
}

/// The one value of header `name`: `Ok(None)` when it is absent, `Err`
/// when it is sent more than once.
fn one<K: header::AsHeaderName>(headers: &HeaderMap, name: K) -> Result<Option<&HeaderValue>, ()> {
    let mut values = headers.get_all(name).iter();
    let first = values.next();
    match values.next() {
        Some(_) => Err(()),
        None => Ok(first),
    }
}

/// The principal [`guard`] admitted, for the route.
#[derive(Debug, Clone)]
pub struct GuiPrincipal(pub Principal);

/// The middleware on every GUI route: admit (see [`Access::admit`]), hand
/// the route its [`GuiPrincipal`], and mark the answer `no-store` and
/// `nosniff`.
pub async fn guard(State(gui): State<Arc<GuiState>>, mut request: Request, next: Next) -> Response {
    let authority = request.uri().authority().map(|a| a.as_str().to_string());
    let admitted = gui.access.admit(authority.as_deref(), request.headers());
    let mut response = match admitted {
        Ok(principal) => {
            request.extensions_mut().insert(GuiPrincipal(principal));
            next.run(request).await
        }
        Err(refused) => ApiError::new(refused.status, refused.reason).into_response(),
    };
    let headers = response.headers_mut();
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    response
}

/// Authorize `action` for `principal` and audit the decision, allow or
/// deny, before anything happens (docs/GUI.md §2, item 6): `rbac::enforce`
/// against tenant `default`, the only tenant the web acts in, with the
/// audit log the exec bridge uses. A denial, or an audit row that could not
/// be written, is a 403 and nothing may follow it.
///
/// A save calls it with `Action::PlanEdit`, a run with `Action::Run`.
pub fn enforce(
    gui: &GuiState,
    principal: &Principal,
    action: blut::rbac::Action,
) -> Result<(), ApiError> {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX));
    let decision = blut::rbac::enforce(
        Some(principal),
        action,
        &blut::tenant::Tenant::default(),
        &gui.audit_path,
        now,
    );
    if decision.allowed {
        Ok(())
    } else {
        Err(ApiError::new(StatusCode::FORBIDDEN, decision.reason))
    }
}

/// `GET /api/gui/session`: who the token is, and which workspace the editor
/// serves. The page calls it first, to tell a wrong token from an editor
/// that is off.
pub async fn session(
    State(gui): State<Arc<GuiState>>,
    axum::Extension(GuiPrincipal(principal)): axum::Extension<GuiPrincipal>,
) -> Response {
    axum::Json(serde_json::json!({
        "principal": principal.token_id,
        "role": principal.role.as_str(),
        "tenant": principal.tenant.to_string(),
        "workspace": gui.workspace.root().display().to_string(),
    }))
    .into_response()
}

/// Tell the operator how to open the editor: write the launch URL to
/// `<state dir>/gui-<port>.url` (mode 0600), and print the URL itself only
/// when stderr is a terminal (never into a service's journal). Returns the
/// file's path.
pub fn announce(gui: &GuiState, port: u16) -> std::io::Result<PathBuf> {
    use std::io::{IsTerminal as _, Write as _};
    let path = gui.state_dir.join(format!("gui-{port}.url"));
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    let mut file = options.open(&path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    }
    writeln!(file, "{}", gui.access.launch_url())?;
    file.sync_all()?;
    if std::io::stderr().is_terminal() {
        eprintln!("blut-web: editor at {}", gui.access.launch_url());
    } else {
        eprintln!(
            "blut-web: editor URL (with its launch token) written to {}",
            path.display()
        );
    }
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEX: &str = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";

    fn local(port: u16) -> AccessConfig {
        AccessConfig {
            bind: SocketAddr::from(([127, 0, 0, 1], port)),
            allow_remote: false,
            public_origin: None,
        }
    }

    fn store() -> Arc<TokenStore> {
        Arc::new(
            TokenStore::parse(&format!(
                "[[token]]\nid=\"op\"\nhash=\"{}\"\nrole=\"operator\"\ntenant=\"shared\"\n",
                blut::rbac::hash_token("store-secret")
            ))
            .unwrap(),
        )
    }

    fn headers(pairs: &[(&str, &str)]) -> HeaderMap {
        let mut h = HeaderMap::new();
        for (k, v) in pairs {
            h.insert(
                axum::http::HeaderName::from_bytes(k.as_bytes()).unwrap(),
                HeaderValue::from_str(v).unwrap(),
            );
        }
        h
    }

    #[test]
    fn the_token_matches_only_itself() {
        let t = LaunchToken::from_hex(HEX).unwrap();
        assert_eq!(t.hex(), HEX);
        assert!(t.matches(HEX));
        assert!(t.matches(&HEX.to_uppercase()), "hex is case-blind");
        assert!(!t.matches(&HEX[..63]));
        assert!(!t.matches(&format!("{}0", &HEX[..63])));
        assert!(!t.matches(""));
        assert!(LaunchToken::from_hex("zz").is_none());
        assert_eq!(format!("{t:?}"), "LaunchToken(<redacted>)");
        let a = LaunchToken::generate().unwrap();
        let b = LaunchToken::generate().unwrap();
        assert_ne!(a.hex(), b.hex(), "two launches, two tokens");
    }

    #[test]
    fn loopback_names_are_accepted_and_nothing_else() {
        let access = Access::new(&local(7838), None, LaunchToken::from_hex(HEX).unwrap()).unwrap();
        assert_eq!(access.hosts(), ["127.0.0.1:7838", "localhost:7838"]);
        assert_eq!(
            access.origins(),
            ["http://127.0.0.1:7838", "http://localhost:7838"]
        );
        assert_eq!(
            access.launch_url(),
            format!("http://127.0.0.1:7838/plan#token={HEX}")
        );
        let bearer = format!("Bearer {HEX}");
        let ok = |h: &[(&str, &str)]| access.admit(None, &headers(h));
        let p = ok(&[("host", "localhost:7838"), ("authorization", &bearer)]).unwrap();
        assert_eq!(p.token_id, LAUNCH_PRINCIPAL);
        assert_eq!(p.role, Role::Operator);
        // DNS rebinding: the attacker's own name.
        let r = ok(&[("host", "evil.example:7838"), ("authorization", &bearer)]).unwrap_err();
        assert_eq!(r.status, StatusCode::FORBIDDEN);
        // Another port is another server.
        assert!(ok(&[("host", "localhost:9999"), ("authorization", &bearer)]).is_err());
        // No host at all.
        assert!(ok(&[("authorization", &bearer)]).is_err());
        // The request's authority stands in for a missing Host (HTTP/2).
        assert!(
            access
                .admit(
                    Some("127.0.0.1:7838"),
                    &headers(&[("authorization", &bearer)])
                )
                .is_ok()
        );
    }

    #[test]
    fn foreign_origins_and_cross_site_fetches_are_refused() {
        let access = Access::new(&local(7838), None, LaunchToken::from_hex(HEX).unwrap()).unwrap();
        let bearer = format!("Bearer {HEX}");
        let with = |extra: (&str, &str)| {
            access.admit(
                None,
                &headers(&[
                    ("host", "127.0.0.1:7838"),
                    ("authorization", &bearer),
                    extra,
                ]),
            )
        };
        assert!(with(("origin", "http://127.0.0.1:7838")).is_ok());
        assert!(with(("origin", "HTTP://LOCALHOST:7838")).is_ok());
        for origin in [
            "https://evil.example",
            "http://localhost:3000",
            "null",
            "http://127.0.0.1:7838.evil.example",
        ] {
            assert_eq!(
                with(("origin", origin)).unwrap_err().status,
                StatusCode::FORBIDDEN,
                "{origin}"
            );
        }
        assert!(with(("sec-fetch-site", "same-origin")).is_ok());
        assert!(with(("sec-fetch-site", "none")).is_ok());
        for site in ["cross-site", "same-site"] {
            assert!(with(("sec-fetch-site", site)).is_err(), "{site}");
        }
    }

    #[test]
    fn a_checked_header_sent_twice_is_refused_not_resolved() {
        let access = Access::new(&local(7838), None, LaunchToken::from_hex(HEX).unwrap()).unwrap();
        let bearer = format!("Bearer {HEX}");
        let good = || headers(&[("host", "127.0.0.1:7838"), ("authorization", &bearer)]);
        assert!(access.admit(None, &good()).is_ok());
        // `good()` with header `name` sent as `value`, once or twice.
        let sent = |name: &str, value: &str, times: usize| {
            let mut h = good();
            let name = axum::http::HeaderName::from_bytes(name.as_bytes()).unwrap();
            h.remove(&name);
            for _ in 0..times {
                h.append(name.clone(), HeaderValue::from_str(value).unwrap());
            }
            access.admit(None, &h).map(|p| p.token_id)
        };
        // Each value is good alone; twice it is refused, because which copy
        // a proxy or a framework reads is not this server's to guess.
        for (name, value, status) in [
            ("host", "127.0.0.1:7838", StatusCode::FORBIDDEN),
            ("origin", "http://127.0.0.1:7838", StatusCode::FORBIDDEN),
            ("sec-fetch-site", "same-origin", StatusCode::FORBIDDEN),
            ("authorization", bearer.as_str(), StatusCode::UNAUTHORIZED),
        ] {
            assert_eq!(
                sent(name, value, 1).as_deref(),
                Ok(LAUNCH_PRINCIPAL),
                "{name} once"
            );
            assert_eq!(
                sent(name, value, 2).unwrap_err().status,
                status,
                "{name} twice"
            );
        }
    }

    #[test]
    fn the_host_header_and_the_authority_must_agree() {
        let access = Access::new(&local(7838), None, LaunchToken::from_hex(HEX).unwrap()).unwrap();
        let bearer = format!("Bearer {HEX}");
        let with_host = |host: &str| headers(&[("host", host), ("authorization", &bearer)]);
        // Same name, in any case.
        assert!(
            access
                .admit(Some("LOCALHOST:7838"), &with_host("localhost:7838"))
                .is_ok()
        );
        // An absolute-form request line naming this server, with the
        // rebinding page's own Host header.
        assert_eq!(
            access
                .admit(Some("127.0.0.1:7838"), &with_host("evil.example:7838"))
                .unwrap_err()
                .status,
            StatusCode::FORBIDDEN
        );
        // ...and the other way round.
        assert!(
            access
                .admit(Some("evil.example:7838"), &with_host("127.0.0.1:7838"))
                .is_err()
        );
        // A Host that is not visible ASCII is refused, not replaced by the
        // authority.
        let mut h = headers(&[("authorization", &bearer)]);
        h.insert(
            header::HOST,
            HeaderValue::from_bytes(b"127.0.0.1:7838\xff").unwrap(),
        );
        assert!(access.admit(Some("127.0.0.1:7838"), &h).is_err());
    }

    #[test]
    fn a_request_needs_the_launch_token_or_a_store_token() {
        let access = Access::new(
            &local(7838),
            Some(store()),
            LaunchToken::from_hex(HEX).unwrap(),
        )
        .unwrap();
        let as_ = |auth: Option<&str>| {
            let mut h = vec![("host", "127.0.0.1:7838")];
            if let Some(a) = auth {
                h.push(("authorization", a));
            }
            access.admit(None, &headers(&h))
        };
        assert_eq!(as_(None).unwrap_err().status, StatusCode::UNAUTHORIZED);
        assert_eq!(
            as_(Some("Bearer nope")).unwrap_err().status,
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            as_(Some(HEX)).unwrap_err().status,
            StatusCode::UNAUTHORIZED,
            "the scheme is required"
        );
        assert_eq!(as_(Some("Bearer store-secret")).unwrap().token_id, "op");
        assert_eq!(
            as_(Some(&format!("Bearer {HEX}"))).unwrap().token_id,
            LAUNCH_PRINCIPAL
        );
    }

    #[test]
    fn remote_use_needs_every_opt_in() {
        let token = || LaunchToken::from_hex(HEX).unwrap();
        let lan = SocketAddr::from(([192, 168, 1, 5], 7838));
        let cfg = |allow_remote, public_origin: Option<&str>| AccessConfig {
            bind: lan,
            allow_remote,
            public_origin: public_origin.map(String::from),
        };
        let why = Access::new(&cfg(false, None), Some(store()), token()).unwrap_err();
        assert!(why.contains("--allow-remote-gui"), "{why}");
        let why = Access::new(&cfg(true, Some("https://blut.lab")), None, token()).unwrap_err();
        assert!(why.contains("token store"), "{why}");
        let why = Access::new(&cfg(true, None), Some(store()), token()).unwrap_err();
        assert!(why.contains("--public-origin"), "{why}");
        for bad in [
            "http://blut.lab",
            "https://",
            "https://u@blut.lab",
            "https://blut.lab/x",
        ] {
            assert!(
                Access::new(&cfg(true, Some(bad)), Some(store()), token()).is_err(),
                "{bad}"
            );
        }
        let why = Access::new(
            &AccessConfig {
                public_origin: Some("https://blut.lab".into()),
                ..local(7838)
            },
            Some(store()),
            token(),
        )
        .unwrap_err();
        assert!(why.contains("--allow-remote-gui"), "{why}");

        let access = Access::new(
            &cfg(true, Some("https://Blut.Lab/")),
            Some(store()),
            token(),
        )
        .unwrap();
        assert_eq!(access.hosts(), ["blut.lab", "blut.lab:443"]);
        assert_eq!(access.origins(), ["https://blut.lab"]);
        assert_eq!(
            access.launch_url(),
            format!("https://blut.lab/plan#token={HEX}")
        );
        let bearer = format!("Bearer {HEX}");
        assert!(
            access
                .admit(
                    None,
                    &headers(&[("host", "blut.lab"), ("authorization", &bearer)])
                )
                .is_ok()
        );
        // The raw address is not a name the server answers to: TLS only.
        assert!(
            access
                .admit(
                    None,
                    &headers(&[("host", "192.168.1.5:7838"), ("authorization", &bearer)])
                )
                .is_err()
        );

        // A TLS proxy on this host forwarding to loopback.
        let proxied = Access::new(
            &AccessConfig {
                allow_remote: true,
                public_origin: Some("https://blut.lab:8443".into()),
                ..local(7838)
            },
            Some(store()),
            token(),
        )
        .unwrap();
        assert_eq!(
            proxied.hosts(),
            ["127.0.0.1:7838", "localhost:7838", "blut.lab:8443"]
        );
    }
}
