// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Concrete out-of-process notification sinks (ADR 0094). Slack, Discord,
//! ntfy and SMTP are off-box: each sends a typed notice's JSON
//! ([`OffBoxBody`]) and refuses anything else.

use blut_types::secrets::SecretRef;

use crate::config::SinkSpec;
use crate::{ExecSink, NotifySink, OffBoxBody, Payload, SinkBoundary};

/// The typed body of `payload`: an off-box sink sends nothing else.
fn off_box_body(payload: Payload<'_>) -> Result<&OffBoxBody, String> {
    match payload {
        Payload::OffBox(body) => Ok(body),
        Payload::Local(_) => Err("an off-box sink takes only a typed notice".to_string()),
    }
}

pub fn build_sink(spec: &SinkSpec) -> Result<Box<dyn NotifySink>, String> {
    match spec {
        SinkSpec::Slack { webhook, .. } => Ok(Box::new(HttpSink {
            kind: HttpKind::Slack,
            endpoint: HttpEndpoint::Secret(webhook.clone()),
            token: None,
        })),
        SinkSpec::Discord { webhook, .. } => Ok(Box::new(HttpSink {
            kind: HttpKind::Discord,
            endpoint: HttpEndpoint::Secret(webhook.clone()),
            token: None,
        })),
        SinkSpec::Ntfy {
            server,
            topic,
            token,
            ..
        } => {
            let safe_topic = !topic.is_empty()
                && topic != "."
                && topic != ".."
                && topic
                    .chars()
                    .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.'));
            let mut endpoint = reqwest::Url::parse(server)
                .map_err(|_| format!("ntfy sink {:?} has an invalid server URL", spec.name()))?;
            if endpoint.scheme() != "https"
                || endpoint.cannot_be_a_base()
                || endpoint.query().is_some()
                || endpoint.fragment().is_some()
                || !safe_topic
            {
                return Err(format!(
                    "ntfy sink {:?} requires a base https URL and one safe topic segment",
                    spec.name()
                ));
            }
            endpoint
                .path_segments_mut()
                .map_err(|()| format!("ntfy sink {:?} URL is not hierarchical", spec.name()))?
                .pop_if_empty()
                .push(topic);
            Ok(Box::new(HttpSink {
                kind: HttpKind::Ntfy,
                endpoint: HttpEndpoint::Public(endpoint.into()),
                token: token.clone(),
            }))
        }
        SinkSpec::Smtp {
            server,
            port,
            from,
            to,
            username,
            password,
            ..
        } => {
            if !matches!((username, password), (None, None) | (Some(_), Some(_))) {
                return Err(format!(
                    "smtp sink {:?} requires both username and password, or neither",
                    spec.name()
                ));
            }
            if to.is_empty() {
                return Err(format!("smtp sink {:?} has no recipients", spec.name()));
            }
            if server.trim().is_empty()
                || port.is_some_and(|port| port == 0)
                || from.parse::<lettre::message::Mailbox>().is_err()
                || to
                    .iter()
                    .any(|address| address.parse::<lettre::message::Mailbox>().is_err())
            {
                return Err(format!(
                    "smtp sink {:?} has invalid addressing",
                    spec.name()
                ));
            }
            Ok(Box::new(SmtpSink {
                server: server.clone(),
                port: *port,
                from: from.clone(),
                to: to.clone(),
                username: username.clone(),
                password: password.clone(),
            }))
        }
        SinkSpec::Exec {
            program,
            args,
            boundary,
            ..
        } => {
            if program.is_empty() {
                return Err(format!("exec sink {:?} has no program", spec.name()));
            }
            Ok(Box::new(ExecSink::new(
                program,
                args.iter().map(std::ffi::OsString::from).collect(),
                *boundary,
            )))
        }
    }
}

fn resolve_secret(reference: &SecretRef) -> Result<String, String> {
    if reference.restricted {
        return Err(format!(
            "credential reference {:?} is restricted and cannot resolve in a sidecar",
            reference.name
        ));
    }
    std::env::var(&reference.name)
        .map_err(|_| format!("credential reference {:?} is unavailable", reference.name))
}

enum HttpEndpoint {
    Public(String),
    Secret(SecretRef),
}

enum HttpKind {
    Slack,
    Discord,
    Ntfy,
}

struct HttpSink {
    kind: HttpKind,
    endpoint: HttpEndpoint,
    token: Option<SecretRef>,
}

impl NotifySink for HttpSink {
    fn boundary(&self) -> SinkBoundary {
        SinkBoundary::OffBox
    }

    fn send(&mut self, payload: Payload<'_>) -> Result<(), String> {
        let body = off_box_body(payload)?.as_str();
        let endpoint = match &self.endpoint {
            HttpEndpoint::Public(endpoint) => endpoint.clone(),
            HttpEndpoint::Secret(reference) => resolve_secret(reference)?,
        };
        if !endpoint.starts_with("https://") {
            return Err("HTTP notification endpoint must use https".to_string());
        }
        let client = http_client()?;
        let request = match self.kind {
            HttpKind::Slack => client
                .post(&endpoint)
                .json(&serde_json::json!({"text": body})),
            HttpKind::Discord => client
                .post(&endpoint)
                .json(&serde_json::json!({"content": body})),
            HttpKind::Ntfy => {
                let mut request = client
                    .post(&endpoint)
                    .header("content-type", "text/plain; charset=utf-8")
                    .body(body.to_string());
                if let Some(reference) = &self.token {
                    let token = resolve_secret(reference)?;
                    request = request.bearer_auth(token);
                }
                request
            }
        };
        let response = request
            .send()
            .map_err(|_| "HTTP notification request failed".to_string())?;
        if response.status().is_success() {
            Ok(())
        } else {
            Err(format!(
                "HTTP notification endpoint returned {}",
                response.status()
            ))
        }
    }
}

struct SmtpSink {
    server: String,
    port: Option<u16>,
    from: String,
    to: Vec<String>,
    username: Option<SecretRef>,
    password: Option<SecretRef>,
}

impl NotifySink for SmtpSink {
    fn boundary(&self) -> SinkBoundary {
        SinkBoundary::OffBox
    }

    fn send(&mut self, payload: Payload<'_>) -> Result<(), String> {
        use lettre::{Message, SmtpTransport, Transport as _};

        let body = off_box_body(payload)?.as_str().to_string();
        let from = self
            .from
            .parse()
            .map_err(|_| "invalid SMTP from address".to_string())?;
        let mut builder = Message::builder().from(from).subject("BLUT notification");
        for recipient in &self.to {
            builder = builder.to(recipient
                .parse()
                .map_err(|_| "invalid SMTP recipient address".to_string())?);
        }
        let message = builder
            .body(body)
            .map_err(|_| "build SMTP notification".to_string())?;
        #[expect(
            clippy::disallowed_methods,
            reason = "the SMTP sink, an EGRESS entry (export::surfaces)"
        )]
        let mut transport = SmtpTransport::relay(&self.server)
            .map_err(|_| "build TLS SMTP transport".to_string())?;
        if let Some(port) = self.port {
            transport = transport.port(port);
        }
        if let (Some(username), Some(password)) = (&self.username, &self.password) {
            transport =
                transport.credentials(lettre::transport::smtp::authentication::Credentials::new(
                    resolve_secret(username)?,
                    resolve_secret(password)?,
                ));
        }
        transport
            .build()
            .send(&message)
            .map(|_| ())
            .map_err(|_| "SMTP notification request failed".to_string())
    }
}

/// The client every HTTP notification is posted with. It follows no
/// redirect (EMIT-S2): the endpoint is checked to be `https` and named by the
/// owner, and a redirect would post the notice, the ntfy token with it, to
/// a host neither check saw, plain `http` included. A redirect is a failed
/// send.
fn http_client() -> Result<reqwest::blocking::Client, String> {
    #[expect(
        clippy::disallowed_methods,
        reason = "the Slack and ntfy posts, an EGRESS entry (export::surfaces)"
    )]
    let builder = reqwest::blocking::Client::builder();
    builder
        .timeout(std::time::Duration::from_secs(15))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|_| "build HTTP notification client".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A loopback server that answers every request with `status` and
    /// `Location: location`, and how many requests it has read.
    fn answering(
        status: &'static str,
        location: String,
    ) -> (String, std::sync::Arc<std::sync::atomic::AtomicUsize>) {
        use std::io::{Read as _, Write as _};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let hits = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen = hits.clone();
        std::thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                seen.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let mut head = Vec::new();
                let mut byte = [0u8; 1];
                while !head.ends_with(b"\r\n\r\n") && stream.read(&mut byte).unwrap_or(0) == 1 {
                    head.push(byte[0]);
                }
                let text = String::from_utf8_lossy(&head).to_ascii_lowercase();
                let length = text
                    .lines()
                    .find_map(|l| l.strip_prefix("content-length:"))
                    .and_then(|n| n.trim().parse::<usize>().ok())
                    .unwrap_or(0);
                let mut body = vec![0u8; length];
                let _ = stream.read_exact(&mut body);
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status}\r\nLocation: {location}\r\nContent-Length: 0\r\n\
                     Connection: close\r\n\r\n"
                );
            }
        });
        (url, hits)
    }

    /// EMIT-S2: the notification client does not follow a redirect, so a
    /// notice reaches only the endpoint the owner named and checked. The
    /// redirect comes back as the response, which `send` reports as a
    /// failure.
    #[test]
    fn a_notification_follows_no_redirect() {
        for status in [
            "307 Temporary Redirect",
            "308 Permanent Redirect",
            "302 Found",
        ] {
            let (elsewhere, hits) = answering("200 OK", String::new());
            let (url, _) = answering(status, format!("{elsewhere}/hook"));
            let response = http_client()
                .unwrap()
                .post(&url)
                .body("notice")
                .send()
                .unwrap();
            assert!(!response.status().is_success(), "{status}");
            assert!(response.status().is_redirection(), "{status}");
            assert_eq!(
                hits.load(std::sync::atomic::Ordering::SeqCst),
                0,
                "{status}"
            );
        }
    }

    #[test]
    fn native_network_sinks_are_off_box_and_exec_declares_its_boundary() {
        let slack = SinkSpec::Slack {
            name: "slack".into(),
            webhook: SecretRef::new("SLACK_URL"),
        };
        assert_eq!(build_sink(&slack).unwrap().boundary(), SinkBoundary::OffBox);

        let exec = SinkSpec::Exec {
            name: "local".into(),
            program: "true".into(),
            args: Vec::new(),
            boundary: SinkBoundary::Local,
        };
        assert_eq!(build_sink(&exec).unwrap().boundary(), SinkBoundary::Local);
    }

    /// An exec sink runs a program this sidecar cannot see into, which may
    /// post anywhere: one that does not say `boundary = "local"` is off-box,
    /// and gets only typed notices.
    #[test]
    fn an_exec_sink_is_off_box_unless_it_says_local() {
        let config = |boundary: &str| {
            crate::config::NotifyConfig::parse(&format!(
                "[[sink]]\nname = \"hook\"\nkind = \"exec\"\nprogram = \"true\"\n{boundary}"
            ))
            .unwrap()
        };
        for (boundary, expected) in [
            ("", SinkBoundary::OffBox),
            ("boundary = \"off_box\"\n", SinkBoundary::OffBox),
            ("boundary = \"local\"\n", SinkBoundary::Local),
        ] {
            let spec = &config(boundary).sink[0];
            assert_eq!(
                build_sink(spec).unwrap().boundary(),
                expected,
                "{boundary:?}"
            );
        }
    }

    /// An off-box sink handed a local message refuses it before any
    /// request: no free text reaches the network, even past `deliver`.
    #[test]
    fn an_off_box_sink_refuses_free_text() {
        let envelope = crate::NotificationEnvelope {
            tenant: blut_types::tenant::Tenant::default(),
            data_class: blut_types::trust::DataClass::Internal,
            summary: "patient Alice".into(),
        };
        for spec in [
            SinkSpec::Slack {
                name: "slack".into(),
                webhook: SecretRef::new("BLUT_NOTIFY_TEST_UNSET"),
            },
            SinkSpec::Smtp {
                name: "mail".into(),
                server: "smtp.invalid".into(),
                port: None,
                from: "a@b.invalid".into(),
                to: vec!["c@d.invalid".into()],
                username: None,
                password: None,
            },
        ] {
            let error = build_sink(&spec)
                .unwrap()
                .send(Payload::Local(&envelope))
                .unwrap_err();
            assert_eq!(error, "an off-box sink takes only a typed notice");
        }
    }

    #[test]
    fn restricted_credential_never_resolves_in_sidecar() {
        assert!(resolve_secret(&SecretRef::restricted("PHI_KEY")).is_err());
    }
}
