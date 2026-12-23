// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut node-exec` end to end through a fake ssh (#144, P144-ssh).
//!
//! Every "remote" process is this test binary re-executed as its ignored
//! `node_child` test, which runs `blut::cli::run_from(<registry with toy
//! stages>, ["blut", "node-exec", ...])`. It is started the way blut starts a
//! remote command: `tests/fixtures/ssh/fake-ssh.sh -o BatchMode=yes -o
//! ControlMaster=no -o ControlPersist=no fakehost -- '<argv>' ...`; the fake
//! drops everything up to `--` and runs the quoted command through `sh`, after
//! printing a login banner. Standard input is always piped and closed when
//! the test is done with it.
//!
//! The wire format is written out by hand here, which pins it from outside
//! the crate.
#![cfg(unix)]

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

use async_trait::async_trait;
use blut::framework::StageError;
use blut::framework::artifact::{Artifact, ContentHash};
use blut::framework::artifact_store::StoredArtifact;
use blut::framework::code_identity::BuildIdentity;
use blut::framework::cookbook::{Catalog, Cookbook};
use blut::framework::resource::Resource;
use blut::framework::stage::{ErasedStageCtor, Stage, StageContext};
use blut::recipes::recipe::RecipeDef;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const ARGS_ENV: &str = "BLUT_SSH_E2E_ARGS";
const BANNER: &str = "Welcome to fakehost (a login banner)";
/// Every wait here is bounded by this; a hang shows as a failure.
const BOUND: Duration = Duration::from_secs(60);

// ── the cookbook the remote registers ──────────────────────────────────

/// One text file.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct TextFile {
    path: PathBuf,
    content_hash: ContentHash,
}

impl Artifact for TextFile {
    const KIND: &'static str = "ssh-e2e.text";
    const SCHEMA: u32 = 1;
    fn content_hash(&self) -> ContentHash {
        self.content_hash
    }
    fn primary_path(&self) -> &Path {
        &self.path
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
struct TextArgs {
    #[serde(default)]
    text: String,
}

/// `()` → a file holding the text and the pid of the process that wrote it.
struct Write_;
#[async_trait]
impl Stage for Write_ {
    const NAME: &'static str = "ssh-e2e.write";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = ();
    type Output = TextFile;
    type Args = TextArgs;
    async fn run(
        &self,
        ctx: &StageContext,
        _input: (),
        args: &TextArgs,
    ) -> Result<TextFile, StageError> {
        let path = ctx.stage_dir.join("out.txt");
        let body = format!("{}\nwritten by pid {}\n", args.text, std::process::id());
        std::fs::write(&path, body).map_err(|source| StageError::Io {
            path: path.clone(),
            source,
        })?;
        Ok(TextFile {
            content_hash: ContentHash::hash_file(&path).map_err(|source| StageError::Io {
                path: path.clone(),
                source,
            })?,
            path,
        })
    }
}

/// Waits until cancelled.
struct Wait;
#[async_trait]
impl Stage for Wait {
    const NAME: &'static str = "ssh-e2e.wait";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = ();
    type Output = TextFile;
    type Args = TextArgs;
    async fn run(
        &self,
        ctx: &StageContext,
        _input: (),
        _args: &TextArgs,
    ) -> Result<TextFile, StageError> {
        ctx.cancel.cancelled().await;
        Err(StageError::Cancelled)
    }
}

struct SshE2eCookbook;
impl Cookbook for SshE2eCookbook {
    fn name(&self) -> &'static str {
        "ssh-e2e"
    }
    fn recipes(&self) -> &'static [&'static RecipeDef] {
        &[]
    }
    fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
        static S: &[(&str, ErasedStageCtor)] = &[
            ("ssh-e2e.write", || std::sync::Arc::new(Write_)),
            ("ssh-e2e.wait", || std::sync::Arc::new(Wait)),
        ];
        S
    }
    fn identity(&self) -> Option<BuildIdentity> {
        Some(BuildIdentity::new("ssh-e2e-cookbook", "1.0.0"))
    }
}

fn registry() -> Catalog {
    let mut reg = Catalog::new();
    reg.register(Box::new(SshE2eCookbook));
    reg
}

/// The "remote" process: the CLI with the arguments in `ARGS_ENV`.
#[test]
#[ignore = "child-process entry for the node-exec e2e tests"]
fn node_child() {
    let Ok(args) = std::env::var(ARGS_ENV) else {
        return;
    };
    let args: Vec<String> = serde_json::from_str(&args).expect("child args");
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    if let Err(error) = rt.block_on(blut::cli::run_from(registry(), args)) {
        eprintln!("child error: {error:#}");
        std::process::exit(1);
    }
}

// ── harness ─────────────────────────────────────────────────────────────

/// A word quoted for a POSIX shell.
fn quote(word: &str) -> String {
    format!("'{}'", word.replace('\'', "'\\''"))
}

/// The "remote" host: its own state directories.
struct Remote {
    root: tempfile::TempDir,
}

/// One `ssh fakehost -- blut node-exec ...` process.
struct Session {
    child: Child,
    stdin: Option<ChildStdin>,
    lines: mpsc::Receiver<String>,
    seen: Vec<String>,
}

impl Remote {
    fn new() -> Self {
        Self {
            root: tempfile::tempdir().unwrap(),
        }
    }

    fn path(&self) -> &Path {
        self.root.path()
    }

    fn jobs_dir(&self) -> PathBuf {
        self.path().join("jobs")
    }

    /// Give the remote a `broker.toml` whose one rule holds every node: free
    /// RAM reads 4 GiB and the rule wants 12.
    fn hold_by_rule(&self) {
        std::fs::write(
            self.path().join("broker.toml"),
            "[[rules]]\nname = \"free_ram\"\nmetric = \"ram_available_gib\"\ncmp = \">=\"\n\
             limit = 12\nreason = \"a node must reach its memory cap\"\n",
        )
        .unwrap();
        std::fs::write(
            self.path().join("readings.json"),
            r#"{"ram_available_gib": 4}"#,
        )
        .unwrap();
    }

    /// Start `blut <args>` on the remote through the fake ssh.
    fn ssh(&self, args: &[&str]) -> Session {
        let exe = std::env::current_exe().unwrap();
        let remote_argv = [
            exe.to_str().unwrap(),
            "node_child",
            "--exact",
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ];
        let command = remote_argv
            .iter()
            .map(|w| quote(w))
            .collect::<Vec<_>>()
            .join(" ");
        let mut argv = vec!["blut".to_string()];
        argv.extend(args.iter().map(|a| a.to_string()));
        let fake_ssh = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ssh/fake-ssh.sh");
        let p = self.path();
        let stderr = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(p.join("stderr.log"))
            .unwrap();
        let mut child = Command::new(fake_ssh)
            .args([
                "-o",
                "BatchMode=yes",
                "-o",
                "ControlMaster=no",
                "-o",
                "ControlPersist=no",
                "fakehost",
                "--",
                &command,
            ])
            .env(ARGS_ENV, serde_json::to_string(&argv).unwrap())
            .env("FAKE_SSH_BANNER", BANNER)
            .env("HOME", p.join("home"))
            .env("XDG_CONFIG_HOME", p.join("xdg-config"))
            .env("XDG_DATA_HOME", p.join("xdg-data"))
            .env("XDG_STATE_HOME", p.join("xdg-state"))
            .env("XDG_CACHE_HOME", p.join("xdg-cache"))
            .env("XDG_RUNTIME_DIR", p.join("xdg-runtime"))
            .env("LAMU_TRAIN_JOBS_DIR", self.jobs_dir())
            .env("LAMU_TRAIN_DATA_DIR", p.join("data"))
            .env("BLUT_ADMISSION_DIR", p.join("admission"))
            // A missing file means no broker.toml until hold_by_rule writes one.
            .env("BLUT_BROKER_CONFIG", p.join("broker.toml"))
            .env("BLUT_ADMISSION_READINGS", p.join("readings.json"))
            .env("BLUT_NO_CONTAIN", "1")
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("RUST_LOG", "warn")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(stderr)
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let (tx, lines) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        Session {
            stdin: child.stdin.take(),
            child,
            lines,
            seen: Vec::new(),
        }
    }

    fn stderr(&self) -> String {
        std::fs::read_to_string(self.path().join("stderr.log")).unwrap_or_default()
    }

    /// The remote's code identity, from a probe.
    fn code_identity(&self) -> String {
        let reply = self.probe(json!({}));
        reply["code_identity"].as_str().unwrap().to_string()
    }

    /// Run `node-exec --probe` with `request`; its reply.
    fn probe(&self, request: Value) -> Value {
        let mut session = self.ssh(&["node-exec", "--probe"]);
        session.send(&request);
        session.close_stdin();
        let reply = session
            .next_json(self)
            .expect("a probe reply before the end of output");
        assert_eq!(session.exit(self), Some(0), "{}", self.stderr());
        reply
    }
}

impl Session {
    fn send(&mut self, msg: &Value) {
        let stdin = self.stdin.as_mut().expect("stdin still open");
        writeln!(stdin, "{msg}").unwrap();
        stdin.flush().unwrap();
    }

    fn close_stdin(&mut self) {
        drop(self.stdin.take());
    }

    /// The next stdout line that is a JSON object; `None` at end of output.
    fn next_json(&mut self, remote: &Remote) -> Option<Value> {
        loop {
            match self.lines.recv_timeout(BOUND) {
                Ok(line) => {
                    self.seen.push(line.clone());
                    if line.trim_start().starts_with('{')
                        && let Ok(value) = serde_json::from_str::<Value>(&line)
                    {
                        return Some(value);
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => return None,
                Err(mpsc::RecvTimeoutError::Timeout) => panic!(
                    "no output within {BOUND:?}; seen {:?}; stderr:\n{}",
                    self.seen,
                    remote.stderr()
                ),
            }
        }
    }

    /// The next message of `type`, collecting the others into `others`.
    fn until(&mut self, remote: &Remote, types: &[&str], others: &mut Vec<Value>) -> Value {
        loop {
            let msg = self.next_json(remote).unwrap_or_else(|| {
                panic!(
                    "output ended before {types:?}; seen {:?}; stderr:\n{}",
                    self.seen,
                    remote.stderr()
                )
            });
            if types.contains(&msg["type"].as_str().unwrap_or_default()) {
                return msg;
            }
            others.push(msg);
        }
    }

    fn exit(mut self, remote: &Remote) -> Option<i32> {
        self.close_stdin();
        let deadline = std::time::Instant::now() + BOUND;
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                return status.code();
            }
            if std::time::Instant::now() > deadline {
                let _ = self.child.kill();
                panic!("node-exec did not exit; stderr:\n{}", remote.stderr());
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

fn hello(identity: &str) -> Value {
    json!({"type": "hello", "code_identity": identity, "protocol": 1})
}

fn hex_bincode_artifact(hex: &str) -> StoredArtifact {
    let mut bytes = vec![0u8; hex.len() / 2];
    faster_hex::hex_decode(hex.as_bytes(), &mut bytes).unwrap();
    bincode::deserialize(&bytes).unwrap()
}

// ── tests ──────────────────────────────────────────────────────────────

#[test]
fn probe_round_trip_skips_banner_lines() {
    let remote = Remote::new();
    let mut session = remote.ssh(&["node-exec", "--probe"]);
    session.send(&json!({"needs": {"cpu_millis": 1000}, "class": "batch"}));
    session.close_stdin();
    let reply = session.next_json(&remote).expect("a probe reply");
    assert_eq!(
        session.seen.first().map(String::as_str),
        Some(BANNER),
        "the banner came first and was skipped"
    );
    assert_eq!(reply["verdict"], "admit", "{reply}");
    let identity = reply["code_identity"].as_str().unwrap();
    assert_eq!(identity.len(), 64);
    assert!(identity.bytes().all(|b| b.is_ascii_hexdigit()));
    assert!(!reply["host"].as_str().unwrap().is_empty());
    assert_eq!(session.exit(&remote), Some(0), "{}", remote.stderr());
}

#[test]
fn probe_answers_the_remote_hosts_rules() {
    let remote = Remote::new();
    remote.hold_by_rule();
    let reply = remote.probe(json!({"class": "ci"}));
    assert_eq!(reply["verdict"], "hold", "{reply}");
    let hold = &reply["hold"][0];
    assert_eq!(hold["rule"], "free_ram");
    assert_eq!(hold["current"], 4.0);
    assert_eq!(hold["limit"], 12.0);
}

/// The custody record digest the exec requests point at.
const ORIGIN_RECORD: &str = "5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e";

#[test]
fn exec_round_trip_returns_the_output_with_its_bytes() {
    let remote = Remote::new();
    let identity = remote.code_identity();
    let mut session = remote.ssh(&["node-exec"]);
    session.send(&hello(&identity));
    session.send(&json!({
        "type": "node_exec_request",
        "job_id": "e2e-job",
        "node_idx": 4,
        "stage": "ssh-e2e.write",
        "args": {"text": "over ssh"},
        "class": "batch",
        // An Open job's node, pointing at its custody record: a node
        // server refuses any other (docs/EXPORT_BOUNDARY.md §4.3).
        "custody": "Internal",
        "origin_record": ORIGIN_RECORD,
    }));
    let mut events = Vec::new();
    let ack = session.until(&remote, &["hello_ack"], &mut events);
    assert_eq!(ack["code_identity"], identity.as_str());
    let end = session.until(&remote, &["result", "error"], &mut events);
    assert_eq!(end["type"], "result", "{end}; stderr:\n{}", remote.stderr());
    // Input stays open until the result is in; closing it now ends the call.
    assert_eq!(session.exit(&remote), Some(0), "{}", remote.stderr());

    let kinds: Vec<&str> = events
        .iter()
        .map(|e| e["event"]["kind"].as_str().unwrap_or_default())
        .collect();
    assert!(kinds.contains(&"stage_begin"), "{kinds:?}");
    assert!(kinds.contains(&"stage_end"), "{kinds:?}");

    let output = hex_bincode_artifact(end["output"].as_str().unwrap());
    assert_eq!(
        output.manifest.content_id.to_string(),
        end["content_id"].as_str().unwrap()
    );
    let pack = String::from_utf8_lossy(&output.pack);
    assert!(pack.contains("over ssh\nwritten by pid"), "{pack}");
    // The node ran in a job directory of its own on the remote.
    assert!(
        remote
            .jobs_dir()
            .join("e2e-job.n4")
            .join("status.jsonl")
            .is_file()
    );
}

#[test]
fn exec_held_by_a_remote_rule_is_cancelled_by_closing_stdin() {
    let remote = Remote::new();
    remote.hold_by_rule();
    let identity = remote.code_identity();
    let mut session = remote.ssh(&["node-exec"]);
    session.send(&hello(&identity));
    session.send(&json!({
        "type": "node_exec_request",
        "job_id": "e2e-held",
        "node_idx": 0,
        "stage": "ssh-e2e.wait",
        "class": "ci",
        // An Open job's node, pointing at its custody record: a node
        // server refuses any other (docs/EXPORT_BOUNDARY.md §4.3).
        "custody": "Internal",
        "origin_record": ORIGIN_RECORD,
    }));
    let mut events = Vec::new();
    loop {
        let msg = session.until(&remote, &["event", "result", "error"], &mut events);
        assert_eq!(msg["type"], "event", "{msg}");
        if msg["event"]["kind"] == "stage_held" {
            assert_eq!(msg["event"]["hold"][0]["rule"], "free_ram", "{msg}");
            break;
        }
    }
    session.close_stdin();
    let end = session.until(&remote, &["result", "error"], &mut events);
    assert_eq!(end["type"], "error", "{end}");
    assert!(
        end["message"].as_str().unwrap().contains("cancelled"),
        "{end}"
    );
    assert_eq!(session.exit(&remote), Some(1), "{}", remote.stderr());
}

#[test]
fn exec_refuses_another_code_identity() {
    let remote = Remote::new();
    let identity = remote.code_identity();
    let other = "0".repeat(64);
    let mut session = remote.ssh(&["node-exec"]);
    session.send(&hello(&other));
    let mut skipped = Vec::new();
    let ack = session.until(&remote, &["hello_ack"], &mut skipped);
    assert_eq!(ack["code_identity"], identity.as_str());
    let end = session.until(&remote, &["error"], &mut skipped);
    let message = end["message"].as_str().unwrap();
    assert!(
        message.contains(&other) && message.contains(&identity),
        "{message}"
    );
    assert_eq!(session.exit(&remote), Some(1), "{}", remote.stderr());
    assert!(
        !remote.jobs_dir().exists()
            || std::fs::read_dir(remote.jobs_dir())
                .unwrap()
                .next()
                .is_none()
    );
}
