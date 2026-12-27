// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The `blut node-exec` wire protocol (#144, P144-ssh): newline-delimited
//! JSON over the remote process's standard streams.
//!
//! Exec (`blut node-exec`):
//!
//! ```text
//! client -> server   {"type":"hello","code_identity":"<hex>","protocol":1}
//!                    {"type":"node_exec_request","job_id":..,"node_idx":..,"stage":..,
//!                     "args":..,"input":"<hex>","needs":..,"class":..,"timeout":..}
//! server -> client   {"type":"hello_ack","code_identity":"<hex>"}
//!                    {"type":"event","event":{"kind":"stage_held",..}}   (any number)
//!                    {"type":"result","output":"<hex>","content_id":".."}
//!                 or {"type":"error","message":".."}
//! ```
//!
//! Artifacts (`input`, `output`) are the hex of the bincode of a
//! [`StoredArtifact`]: the typed handle plus every backing byte, so the other
//! side never needs a path from this one. A missing `input` means the graph
//! input `()`.
//!
//! The server's output starts with an empty line, so a banner printed without
//! a final newline never joins the first message.
//!
//! The server compares the two code identities and, when they differ, sends
//! its `hello_ack` and then an `error` naming both digests; the client checks
//! the `hello_ack` too. The client skips every stdout line that is not a
//! protocol message (login banners, a test harness's own output). The client
//! keeps stdin open until it has the `result`; end of input before then
//! cancels the node.
//!
//! Probe (`blut node-exec --probe`): the client sends one
//! [`ProbeRequest`] line and closes stdin; the server answers one
//! [`ProbeReply`] line with what its host admission says now, taking no lease.

use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWrite, AsyncWriteExt};

use blut_types::admission::{HoldReason, NodeResources, QueueClass, ResourceNeeds};

use crate::framework::artifact::ArtifactContentId;
use crate::framework::artifact_store::StoredArtifact;
use crate::framework::retry::StageTimeout;
use crate::framework::status::StageEvent;

/// The protocol version this build speaks.
pub(crate) const PROTOCOL_VERSION: u32 = 1;

/// The longest line either side reads: two hex digits per byte of the largest
/// object the store accepts, plus room for the JSON around it.
pub(crate) const MAX_LINE_BYTES: u64 =
    2 * crate::framework::object_store::MAX_OBJECT_SIZE + (1 << 20);

/// A message from the client.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum ClientMsg {
    /// The first line: who is asking.
    Hello {
        /// Hex digest of the client's code identity.
        code_identity: String,
        /// The protocol version the client speaks.
        protocol: u32,
    },
    /// The second line: the node to run.
    NodeExecRequest(Box<NodeExecRequest>),
}

/// One plan node to run on the server's host.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct NodeExecRequest {
    /// The submitter's job id. The server's job directory and admission
    /// requests are named after it.
    pub job_id: String,
    /// The node's index in the submitter's plan.
    pub node_idx: u32,
    /// The stage to run, by registered name.
    pub stage: String,
    /// The stage's arguments.
    #[serde(default)]
    pub args: serde_json::Value,
    /// The node's input; `None` is the graph input `()`.
    #[serde(
        default,
        with = "hex_bincode_opt",
        skip_serializing_if = "Option::is_none"
    )]
    pub input: Option<StoredArtifact>,
    /// The node's host needs; `None` derives them from the stage, as a local
    /// run does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub needs: Option<ResourceNeeds>,
    /// The queue class the node waits in.
    #[serde(default)]
    pub class: QueueClass,
    /// The node's timeout; `None` keeps the stage's own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout: Option<StageTimeout>,
    /// The submitting job's tenant. The server runs the node in it and
    /// records it in the node's job directory, which its sidecars read.
    #[serde(default)]
    pub tenant: crate::tenant::Tenant,
    /// The submitting job's effective custody when it sent the node
    /// (docs/EXPORT_BOUNDARY.md §4.3): Internal when Open. The submitter
    /// sends only a node it may leave with; the server refuses one whose
    /// tenant or custody is restricted. Missing reads Restricted.
    #[serde(default = "restricted")]
    pub custody: blut_types::trust::DataClass,
    /// The SHA-256 of the submitting job's `custody.json`, which the server
    /// records in `custody.remote.json`. Missing: the server refuses the
    /// node, as it has no record to point at.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin_record: Option<String>,
    /// The checkout the node runs in, when it was sent with it (`sync =
    /// "git"`): the server runs the node only while that tree is still at
    /// the commit sent, and keeps it there while the node runs
    /// ([`super::tree::hold_for_node`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tree: Option<super::tree::TreeUse>,
}

/// A request that names no custody is Restricted.
fn restricted() -> blut_types::trust::DataClass {
    blut_types::trust::DataClass::Restricted
}

impl NodeExecRequest {
    /// Node `node_idx` of `job_id`, running `stage` with `args` on the graph
    /// input, with derived needs, the default class and the stage's timeout,
    /// in the default tenant under a Restricted custody until
    /// [`with_custody`](Self::with_custody) says otherwise.
    pub(crate) fn new(
        job_id: impl Into<String>,
        node_idx: u32,
        stage: impl Into<String>,
        args: serde_json::Value,
    ) -> Self {
        Self {
            job_id: job_id.into(),
            node_idx,
            stage: stage.into(),
            args,
            input: None,
            needs: None,
            class: QueueClass::default(),
            timeout: None,
            tenant: crate::tenant::Tenant::default(),
            custody: restricted(),
            origin_record: None,
            tree: None,
        }
    }

    /// Run in `tenant` under the launch `custody` of the submitting job.
    pub(crate) fn with_custody(
        mut self,
        tenant: crate::tenant::Tenant,
        custody: blut_types::trust::DataClass,
    ) -> Self {
        self.tenant = tenant;
        self.custody = custody;
        self
    }

    /// Point at the submitting job's custody record (its digest).
    pub(crate) fn with_origin_record(mut self, record: Option<String>) -> Self {
        self.origin_record = record;
        self
    }

    /// Run on `input`.
    pub(crate) fn with_input(mut self, input: StoredArtifact) -> Self {
        self.input = Some(input);
        self
    }

    /// Ask for `needs`.
    pub(crate) fn with_needs(mut self, needs: ResourceNeeds) -> Self {
        self.needs = Some(needs);
        self
    }

    /// Wait in `class`.
    pub(crate) fn with_class(mut self, class: QueueClass) -> Self {
        self.class = class;
        self
    }

    /// Bound the node by `timeout`.
    pub(crate) fn with_timeout(mut self, timeout: StageTimeout) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// Run in the checkout `tree`, sent before it.
    pub(crate) fn with_tree(mut self, tree: Option<super::tree::TreeUse>) -> Self {
        self.tree = tree;
        self
    }
}

/// A [`ClientMsg::NodeExecRequest`] line that borrows its request, so the
/// input artifact is not copied to be sent.
#[derive(Debug, Serialize)]
pub(crate) struct RequestLine<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    #[serde(flatten)]
    request: &'a NodeExecRequest,
}

impl<'a> RequestLine<'a> {
    /// The line for `request`.
    pub(crate) fn new(request: &'a NodeExecRequest) -> Self {
        Self {
            kind: "node_exec_request",
            request,
        }
    }
}

/// A message from the server.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum ServerMsg {
    /// The answer to `hello`: the server's code identity.
    HelloAck {
        /// Hex digest of the server's code identity.
        code_identity: String,
    },
    /// A status event of the node, as the server's executor emitted it.
    Event {
        /// The event.
        event: StageEvent,
    },
    /// The node succeeded.
    Result {
        /// The node's output.
        #[serde(with = "hex_bincode")]
        output: StoredArtifact,
        /// The output's content id.
        content_id: ArtifactContentId,
    },
    /// The node did not run, or failed.
    Error {
        /// What went wrong.
        message: String,
    },
}

/// What `node-exec --probe` reads.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct ProbeRequest {
    /// The needs to ask about.
    #[serde(default)]
    pub needs: ResourceNeeds,
    /// The class to ask about.
    #[serde(default)]
    pub class: QueueClass,
}

/// What `node-exec --probe` answers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ProbeReply {
    /// Hex digest of the server's code identity.
    pub code_identity: String,
    /// The server's host name.
    pub host: String,
    /// The host admission's answer.
    #[serde(flatten)]
    pub verdict: ProbeVerdict,
}

/// A [`HostVerdict`](crate::broker::host_admission::HostVerdict) without its
/// lease, as JSON.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub(crate) enum ProbeVerdict {
    /// The host would start the node now.
    Admit {
        /// What it would grant, when it says.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        grant: Option<NodeResources>,
        /// How many nodes its admission runs now (live leases of its
        /// ledger), for `launch = "auto"`'s ranking; absent from a host
        /// without a ledger and from older hosts.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        running: Option<u32>,
    },
    /// The host would hold the node, for these reasons.
    Hold {
        /// Why.
        hold: Vec<HoldReason>,
    },
    /// The host would never run the node.
    Refuse {
        /// Why.
        message: String,
    },
}

/// Write `msg` as one JSON line and flush.
pub(crate) async fn write_line<W, T>(writer: &mut W, msg: &T) -> std::io::Result<()>
where
    W: AsyncWrite + Unpin + ?Sized,
    T: Serialize,
{
    let mut line = serde_json::to_vec(msg).map_err(std::io::Error::other)?;
    line.push(b'\n');
    writer.write_all(&line).await?;
    writer.flush().await
}

/// Read one line into `buf` (cleared first, newline stripped). `Ok(false)` at
/// end of input; an error when the line exceeds [`MAX_LINE_BYTES`].
pub(crate) async fn read_line<R>(reader: &mut R, buf: &mut Vec<u8>) -> std::io::Result<bool>
where
    R: AsyncBufRead + Unpin + ?Sized,
{
    buf.clear();
    let n = reader.take(MAX_LINE_BYTES).read_until(b'\n', buf).await?;
    if n == 0 {
        return Ok(false);
    }
    if buf.last() == Some(&b'\n') {
        buf.pop();
        if buf.last() == Some(&b'\r') {
            buf.pop();
        }
    } else if n as u64 >= MAX_LINE_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("protocol line longer than {MAX_LINE_BYTES} bytes"),
        ));
    }
    Ok(true)
}

/// Parse `line` as a `T`, or `None` when it is not one (a banner line, test
/// harness output, a stage's own print).
pub(crate) fn parse<T: serde::de::DeserializeOwned>(line: &[u8]) -> Option<T> {
    let trimmed = line.trim_ascii();
    if !trimmed.starts_with(b"{") {
        return None;
    }
    serde_json::from_slice(trimmed).ok()
}

/// Hex of the bincode of a value.
fn to_hex_bincode<T: Serialize>(value: &T) -> Result<String, String> {
    let bytes = bincode::serialize(value).map_err(|e| e.to_string())?;
    Ok(faster_hex::hex_string(&bytes))
}

fn from_hex_bincode<T: serde::de::DeserializeOwned>(hex: &str) -> Result<T, String> {
    if !hex.len().is_multiple_of(2) {
        return Err("odd-length hex".to_string());
    }
    let mut bytes = vec![0u8; hex.len() / 2];
    faster_hex::hex_decode(hex.as_bytes(), &mut bytes).map_err(|e| e.to_string())?;
    bincode::deserialize(&bytes).map_err(|e| e.to_string())
}

/// Serde for an artifact as the hex of its bincode.
mod hex_bincode {
    use serde::{Deserialize, Deserializer, Serializer};

    use crate::framework::artifact_store::StoredArtifact;

    pub(super) fn serialize<S: Serializer>(v: &StoredArtifact, s: S) -> Result<S::Ok, S::Error> {
        let hex = super::to_hex_bincode(v).map_err(serde::ser::Error::custom)?;
        s.serialize_str(&hex)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<StoredArtifact, D::Error> {
        let hex = String::deserialize(d)?;
        super::from_hex_bincode(&hex)
            .map_err(|e| serde::de::Error::custom(format!("artifact payload: {e}")))
    }
}

/// [`hex_bincode`] for an optional artifact.
mod hex_bincode_opt {
    use serde::{Deserialize, Deserializer, Serializer};

    use crate::framework::artifact_store::StoredArtifact;

    pub(super) fn serialize<S: Serializer>(
        v: &Option<StoredArtifact>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        match v {
            Some(v) => super::hex_bincode::serialize(v, s),
            None => s.serialize_none(),
        }
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<Option<StoredArtifact>, D::Error> {
        match Option::<String>::deserialize(d)? {
            Some(hex) => super::from_hex_bincode(&hex)
                .map(Some)
                .map_err(|e| serde::de::Error::custom(format!("artifact payload: {e}"))),
            None => Ok(None),
        }
    }
}

/// Hex of a code identity digest.
pub(crate) fn identity_hex(digest: &[u8; 32]) -> String {
    faster_hex::hex_string(digest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framework::artifact::ContentHash;
    use crate::framework::artifact_store::ArtifactManifest;
    use crate::framework::stage::ErasedArtifact;
    use blut_types::admission::HoldKind;

    fn stored() -> StoredArtifact {
        StoredArtifact {
            manifest: ArtifactManifest {
                format_version: crate::framework::artifact_store::ARTIFACT_FORMAT_VERSION,
                erased: ErasedArtifact {
                    kind: "k".into(),
                    schema: 1,
                    payload: vec![1, 2, 3],
                },
                kind: "k".into(),
                schema: 1,
                content_id: ArtifactContentId::from_digest(ContentHash::of_bytes(b"x")),
                logical_hash: ContentHash::of_bytes(b"x"),
                handle_root: "root".into(),
                files: vec![],
                blob_len: 3,
                blob_sha256: ContentHash::of_bytes(b"abc"),
            },
            pack: b"abc".to_vec(),
        }
    }

    fn round_trip_line<T: Serialize + serde::de::DeserializeOwned>(msg: &T) -> T {
        let line = serde_json::to_vec(msg).unwrap();
        assert!(!line.contains(&b'\n'), "one message is one line");
        parse(&line).expect("parses back")
    }

    #[test]
    fn client_messages_round_trip() {
        let hello = ClientMsg::Hello {
            code_identity: "ab".repeat(32),
            protocol: PROTOCOL_VERSION,
        };
        let json = serde_json::to_value(&hello).unwrap();
        assert_eq!(json["type"], "hello");
        assert_eq!(json["protocol"], 1);
        assert!(matches!(
            round_trip_line(&hello),
            ClientMsg::Hello { protocol: 1, .. }
        ));

        let request = NodeExecRequest::new("job-1", 3, "stage", serde_json::json!({"a": 1}))
            .with_input(stored())
            .with_needs(ResourceNeeds::new().with_cpu_millis(2000))
            .with_class(QueueClass::Batch)
            .with_timeout(StageTimeout {
                soft: None,
                hard: Some(std::time::Duration::from_secs(5)),
            })
            .with_custody(
                crate::tenant::Tenant::parse("research/dev").unwrap(),
                blut_types::trust::DataClass::Internal,
            )
            .with_origin_record(Some("ab".repeat(32)));
        let borrowed = serde_json::to_value(RequestLine::new(&request)).unwrap();
        let msg = ClientMsg::NodeExecRequest(Box::new(request));
        let json = serde_json::to_value(&msg).unwrap();
        assert_eq!(borrowed, json, "the borrowed line is the same message");
        assert_eq!(json["type"], "node_exec_request");
        assert_eq!(json["class"], "batch");
        let hex = json["input"].as_str().unwrap();
        assert!(hex.bytes().all(|b| b.is_ascii_hexdigit()));
        match round_trip_line(&msg) {
            ClientMsg::NodeExecRequest(back) => {
                assert_eq!(back.job_id, "job-1");
                assert_eq!(back.node_idx, 3);
                assert_eq!(back.args, serde_json::json!({"a": 1}));
                let input = back.input.unwrap();
                assert_eq!(input.pack, b"abc");
                assert_eq!(input.manifest.erased.payload, vec![1, 2, 3]);
                assert_eq!(back.needs.unwrap().cpu_millis, 2000);
                assert_eq!(back.class, QueueClass::Batch);
                assert!(back.timeout.unwrap().hard.is_some());
                assert_eq!(back.tenant.to_string(), "research/dev");
                assert_eq!(back.custody, blut_types::trust::DataClass::Internal);
                assert_eq!(back.origin_record, Some("ab".repeat(32)));
            }
            other => panic!("{other:?}"),
        }

        // Missing optional fields read as their defaults.
        let minimal: ClientMsg =
            parse(br#"{"type":"node_exec_request","job_id":"j","node_idx":0,"stage":"s"}"#)
                .unwrap();
        match minimal {
            ClientMsg::NodeExecRequest(r) => {
                assert!(r.input.is_none() && r.needs.is_none() && r.timeout.is_none());
                assert_eq!(r.class, QueueClass::default());
                // A request that names no custody is Restricted.
                assert!(r.tenant.is_default());
                assert_eq!(r.custody, blut_types::trust::DataClass::Restricted);
                assert_eq!(r.origin_record, None);
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn server_messages_round_trip() {
        let event = ServerMsg::Event {
            event: StageEvent::StageHeld {
                node_idx: 0,
                stage_name: "s".into(),
                hold: vec![HoldReason::new("free_ram", HoldKind::Ambient)],
            },
        };
        let json = serde_json::to_value(&event).unwrap();
        assert_eq!(json["type"], "event");
        assert_eq!(json["event"]["kind"], "stage_held");
        assert!(matches!(
            round_trip_line(&event),
            ServerMsg::Event {
                event: StageEvent::StageHeld { .. }
            }
        ));

        let content_id = stored().manifest.content_id;
        let result = ServerMsg::Result {
            output: stored(),
            content_id,
        };
        match round_trip_line(&result) {
            ServerMsg::Result {
                output,
                content_id: back,
            } => {
                assert_eq!(back, content_id);
                assert_eq!(output.pack, b"abc");
            }
            other => panic!("{other:?}"),
        }
        for msg in [
            ServerMsg::HelloAck {
                code_identity: "cd".into(),
            },
            ServerMsg::Error {
                message: "no".into(),
            },
        ] {
            let back = round_trip_line(&msg);
            assert_eq!(
                serde_json::to_value(&back).unwrap(),
                serde_json::to_value(&msg).unwrap()
            );
        }
    }

    #[test]
    fn probe_messages_round_trip() {
        let request: ProbeRequest = parse(br#"{"needs":{"cpu_millis":500},"class":"ci"}"#).unwrap();
        assert_eq!(request.needs.cpu_millis, 500);
        assert_eq!(request.class, QueueClass::Ci);
        let empty: ProbeRequest = parse(b"{}").unwrap();
        assert_eq!(empty.class, QueueClass::default());

        for verdict in [
            ProbeVerdict::Admit {
                grant: None,
                running: None,
            },
            ProbeVerdict::Hold {
                hold: vec![HoldReason::new("load", HoldKind::Ambient).with_host("h")],
            },
            ProbeVerdict::Refuse {
                message: "never".into(),
            },
        ] {
            let reply = ProbeReply {
                code_identity: "ef".into(),
                host: "h".into(),
                verdict: verdict.clone(),
            };
            let json = serde_json::to_value(&reply).unwrap();
            assert!(json["verdict"].is_string());
            assert_eq!(round_trip_line(&reply).verdict, verdict);
        }
    }

    #[test]
    fn non_protocol_lines_are_not_messages() {
        for line in [
            &b""[..],
            b"Welcome to gpu-box",
            b"running 1 test",
            b"{not json",
            b"[1,2]",
            br#"{"type":"unknown"}"#,
        ] {
            assert!(parse::<ServerMsg>(line).is_none(), "{line:?}");
        }
        assert!(parse::<ServerMsg>(br#"  {"type":"error","message":"m"}  "#).is_some());
    }

    #[test]
    fn bad_artifact_hex_is_an_error_not_a_panic() {
        for hex in ["0", "zz", "00"] {
            let line = format!(
                r#"{{"type":"result","output":"{hex}","content_id":"{}"}}"#,
                stored().manifest.content_id
            );
            assert!(serde_json::from_str::<ServerMsg>(&line).is_err(), "{hex}");
        }
    }

    #[tokio::test]
    async fn lines_are_read_one_at_a_time() {
        let data = b"first\r\nsecond\nlast".to_vec();
        let mut reader = tokio::io::BufReader::new(&data[..]);
        let mut buf = Vec::new();
        assert!(read_line(&mut reader, &mut buf).await.unwrap());
        assert_eq!(buf, b"first");
        assert!(read_line(&mut reader, &mut buf).await.unwrap());
        assert_eq!(buf, b"second");
        assert!(read_line(&mut reader, &mut buf).await.unwrap());
        assert_eq!(buf, b"last");
        assert!(!read_line(&mut reader, &mut buf).await.unwrap());

        let mut out = Vec::new();
        write_line(&mut out, &ProbeRequest::default())
            .await
            .unwrap();
        assert_eq!(out.last(), Some(&b'\n'));
        assert_eq!(out.iter().filter(|b| **b == b'\n').count(), 1);
    }
}
