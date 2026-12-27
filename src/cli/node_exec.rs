// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut node-exec`: run one plan node sent from another host over SSH
//! (general runner, #144, P144-ssh). Internal; hidden permanently.
//!
//! The submitter runs it as `ssh <host> -- <blut> node-exec` and speaks the
//! protocol in [`crate::ssh::protocol`] over its standard streams. The node is
//! admitted by this host's `broker.toml` (rules and ledger), runs as a
//! one-node plan in a job directory of its own, and its events stream back.
//! `--probe` instead reads one `{needs, class}` line and answers what this
//! host's admission says now. `--receive-tree PATH --commit SHA` instead
//! reads a node's checkout (`sync = "git"`, [`crate::ssh::tree`]).
//!
//! It reads standard input until the result is written or the input ends,
//! and the end of input before the result cancels the node, so every caller
//! pipes standard input and closes it when done; nothing runs it with a
//! terminal as input. The protocol goes to standard output directly; logs go
//! to standard error.
//!
//! The server itself is [`crate::ssh::run_node_exec`], so the in-crate
//! loopback transport can run it too.

use std::io::Read;
use std::pin::Pin;
use std::task::{Context, Poll};

use tokio::io::{AsyncRead, ReadBuf};
use tokio::sync::mpsc;

/// Arguments of `blut node-exec`.
#[derive(clap::Args, Debug)]
pub(crate) struct NodeExecArgs {
    /// Read one `{needs, class}` line, answer what this host's admission says
    /// about it now, and exit. Takes no lease and runs nothing.
    #[arg(long, conflicts_with = "receive_tree")]
    pub probe: bool,
    /// Receive a checkout at this path: a gzipped tar of its commit on
    /// standard input (`sync = "git"`). The path must be Open here as a
    /// place to write.
    #[arg(long, value_name = "PATH", requires = "commit")]
    pub receive_tree: Option<String>,
    /// The commit the received checkout is at.
    #[arg(long, value_name = "SHA", requires = "receive_tree")]
    pub commit: Option<String>,
}

/// Run `blut node-exec`.
pub(crate) async fn run(reg: &crate::framework::Catalog, args: NodeExecArgs) -> anyhow::Result<()> {
    let cfg = crate::ssh::ServeConfig::from_host()?;
    let reader = tokio::io::BufReader::new(stdin_reader());
    if let (Some(path), Some(commit)) = (&args.receive_tree, &args.commit) {
        return crate::ssh::tree::serve_receive(path, commit, reader, tokio::io::stdout(), &cfg)
            .await;
    }
    crate::ssh::run_node_exec(args.probe, reader, tokio::io::stdout(), reg, &cfg).await
}

/// Standard input as an async reader. A plain thread does the blocking reads
/// (not tokio's blocking pool, whose shutdown would wait on a read that only
/// the caller's closing the input ends), so the process exits as soon as the
/// command is done.
fn stdin_reader() -> ChannelReader {
    let (tx, rx) = mpsc::unbounded_channel();
    std::thread::Builder::new()
        .name("node-exec-stdin".into())
        .spawn(move || {
            let mut stdin = std::io::stdin().lock();
            let mut chunk = vec![0u8; 64 * 1024];
            loop {
                match stdin.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        if tx.send(Ok(chunk[..n].to_vec())).is_err() {
                            break;
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        break;
                    }
                }
            }
        })
        .expect("spawn the node-exec stdin reader");
    ChannelReader {
        rx,
        chunk: Vec::new(),
        pos: 0,
    }
}

/// An [`AsyncRead`] over chunks sent through a channel; its end is the
/// sender's drop.
struct ChannelReader {
    rx: mpsc::UnboundedReceiver<std::io::Result<Vec<u8>>>,
    chunk: Vec<u8>,
    pos: usize,
}

impl AsyncRead for ChannelReader {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        out: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        loop {
            if self.pos < self.chunk.len() {
                let n = out.remaining().min(self.chunk.len() - self.pos);
                let start = self.pos;
                out.put_slice(&self.chunk[start..start + n]);
                self.pos += n;
                return Poll::Ready(Ok(()));
            }
            match self.rx.poll_recv(cx) {
                Poll::Ready(Some(Ok(chunk))) => {
                    self.chunk = chunk;
                    self.pos = 0;
                }
                Poll::Ready(Some(Err(e))) => return Poll::Ready(Err(e)),
                Poll::Ready(None) => return Poll::Ready(Ok(())),
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::AsyncReadExt;

    #[tokio::test]
    async fn channel_reader_yields_every_chunk_then_ends() {
        let (tx, rx) = mpsc::unbounded_channel();
        tx.send(Ok(b"hello ".to_vec())).unwrap();
        tx.send(Ok(Vec::new())).unwrap();
        tx.send(Ok(b"world\n".to_vec())).unwrap();
        drop(tx);
        let mut reader = ChannelReader {
            rx,
            chunk: Vec::new(),
            pos: 0,
        };
        let mut out = String::new();
        reader.read_to_string(&mut out).await.unwrap();
        assert_eq!(out, "hello world\n");
    }

    #[tokio::test]
    async fn channel_reader_passes_errors_on() {
        let (tx, rx) = mpsc::unbounded_channel();
        tx.send(Err(std::io::Error::other("broken"))).unwrap();
        let mut reader = ChannelReader {
            rx,
            chunk: Vec::new(),
            pos: 0,
        };
        let mut out = Vec::new();
        assert!(reader.read_to_end(&mut out).await.is_err());
    }
}
