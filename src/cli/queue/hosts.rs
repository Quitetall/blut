// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue hosts`: the configured remote hosts and their reachability (general runner, #144).
//!
//! Without flags it lists the `[hosts.<name>]` of `broker.toml`: the name a
//! node's `launch = "ssh:<name>"` uses, where ssh connects, and the remote
//! blut program. `--probe` also asks every host, over ssh, what its own
//! admission would say now about a node with `--needs` in `--class`
//! (`node-exec --probe` there, which takes no lease): admit, hold (with the
//! remote rule, reading and limit), refuse, or the error that kept it from
//! answering (unreachable, other code).

use std::sync::Arc;

use anyhow::anyhow;
use blut_types::admission::{HoldReason, NodeResources, QueueClass, ResourceNeeds};
use serde::Serialize;

use crate::framework::remote_exec::RemoteExecutor;
use crate::ssh::protocol::{ProbeRequest, ProbeVerdict};
use crate::ssh::transport::{ProcessTransport, SshTarget};

/// Arguments of `blut queue hosts`.
#[derive(clap::Args, Debug)]
pub(crate) struct HostsArgs {
    /// Ask each host's admission (over ssh) what it would say now.
    #[arg(long)]
    probe: bool,
    /// The needs to probe with, e.g. `cpu=2,ram=4G,gpu=1` (default: none).
    #[arg(long, value_name = "SPEC")]
    needs: Option<String>,
    /// The queue class to probe in: interactive, ci or batch.
    #[arg(long, default_value_t = QueueClass::Batch)]
    class: QueueClass,
    /// Print JSON instead of a table.
    #[arg(long)]
    json: bool,
}

/// One configured host, and its probe verdict when asked.
#[derive(Debug, Clone, Serialize)]
struct HostRow {
    name: String,
    /// `[user@]host`.
    ssh: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    port: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    identity: Option<String>,
    blut_bin: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    probe: Option<ProbeRow>,
}

/// What a host answered.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
enum ProbeRow {
    Admit {
        #[serde(skip_serializing_if = "Option::is_none")]
        grant: Option<NodeResources>,
    },
    Hold {
        hold: Vec<HoldReason>,
    },
    Refuse {
        message: String,
    },
    Error {
        message: String,
    },
}

impl ProbeRow {
    /// The table's VERDICT cell.
    fn cell(&self) -> String {
        match self {
            Self::Admit { .. } => "admit".to_string(),
            Self::Hold { hold } if hold.is_empty() => "hold".to_string(),
            Self::Hold { hold } => format!(
                "hold: {}",
                hold.iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join("; ")
            ),
            Self::Refuse { message } => format!("refuse: {message}"),
            Self::Error { message } => format!("error: {message}"),
        }
    }
}

/// Run `blut queue hosts`.
pub(crate) async fn run(_reg: &crate::framework::Catalog, args: HostsArgs) -> anyhow::Result<()> {
    let cfg = crate::config::broker::load()?;
    let named = cfg.hosts.targets().map_err(|e| match &cfg.source {
        Some(source) => anyhow!("{}: {e}", source.display()),
        None => e,
    })?;
    let mut rows: Vec<HostRow> = named
        .iter()
        .map(|(name, target)| row(name, target))
        .collect();
    if args.probe && !named.is_empty() {
        let needs = match args.needs.as_deref() {
            Some(spec) => spec
                .parse::<ResourceNeeds>()
                .map_err(|e| anyhow!("--needs {spec}: {e}"))?,
            None => ResourceNeeds::default(),
        };
        let request = ProbeRequest {
            needs,
            class: args.class,
        };
        let remote = RemoteExecutor::named(Arc::new(ProcessTransport::from_env()), named.clone());
        let verdicts = futures::future::join_all(
            named
                .iter()
                .map(|(_, target)| remote.probe(target, &request)),
        )
        .await;
        for (row, verdict) in rows.iter_mut().zip(verdicts) {
            row.probe = Some(match verdict {
                Ok(ProbeVerdict::Admit { grant, .. }) => ProbeRow::Admit { grant },
                Ok(ProbeVerdict::Hold { hold }) => ProbeRow::Hold { hold },
                Ok(ProbeVerdict::Refuse { message }) => ProbeRow::Refuse { message },
                Err(error) => ProbeRow::Error {
                    message: error.to_string(),
                },
            });
        }
    }
    print!("{}", render(&rows, args.json)?);
    if args.json {
        crate::cli::error_report::note_stdout_json();
    }
    Ok(())
}

fn row(name: &str, target: &SshTarget) -> HostRow {
    HostRow {
        name: name.to_string(),
        ssh: target.destination().unwrap_or_else(|_| target.host.clone()),
        port: target.port,
        identity: target
            .identity
            .as_ref()
            .map(|path| path.display().to_string()),
        blut_bin: target.blut_bin.clone(),
        probe: None,
    }
}

/// `blut queue hosts --json`.
const HOSTS_SCHEMA: &str = "blut.queue-hosts/v1";

/// The output of `blut queue hosts`.
fn render(rows: &[HostRow], json: bool) -> anyhow::Result<String> {
    if json {
        let body = crate::cli::json_out::keyed("hosts", rows);
        return Ok(format!(
            "{}\n",
            crate::cli::json_out::pretty(HOSTS_SCHEMA, &body)?
        ));
    }
    if rows.is_empty() {
        return Ok("no hosts configured ([hosts.<name>] in broker.toml)\n".to_string());
    }
    let probed = rows.iter().any(|row| row.probe.is_some());
    let port = |row: &HostRow| row.port.map_or_else(|| "-".to_string(), |p| p.to_string());
    let name_w = column(rows, "HOST", |row| row.name.len());
    let ssh_w = column(rows, "SSH", |row| row.ssh.len());
    let port_w = column(rows, "PORT", |row| port(row).len());
    let bin_w = column(rows, "BLUT", |row| row.blut_bin.len());
    let line = |name: &str, ssh: &str, port: &str, bin: &str, verdict: Option<&str>| {
        let mut line = format!("{name:<name_w$}  {ssh:<ssh_w$}  {port:>port_w$}  {bin:<bin_w$}");
        match verdict {
            Some(verdict) => {
                line.push_str("  ");
                line.push_str(verdict);
            }
            None => line = line.trim_end().to_string(),
        }
        line.push('\n');
        line
    };
    let mut out = line("HOST", "SSH", "PORT", "BLUT", probed.then_some("VERDICT"));
    for row in rows {
        let verdict = row.probe.as_ref().map(ProbeRow::cell);
        out.push_str(&line(
            &row.name,
            &row.ssh,
            &port(row),
            &row.blut_bin,
            probed.then(|| verdict.as_deref().unwrap_or("-")),
        ));
    }
    Ok(out)
}

fn column(rows: &[HostRow], title: &str, width: impl Fn(&HostRow) -> usize) -> usize {
    rows.iter().map(width).max().unwrap_or(0).max(title.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use blut_types::admission::HoldKind;

    fn rows() -> Vec<HostRow> {
        vec![
            row(
                "gpu-box",
                &SshTarget::new("gpu-box.lan")
                    .with_user("me")
                    .with_port(2222)
                    .with_blut_bin("/opt/blut"),
            ),
            row("lab", &SshTarget::new("lab")),
        ]
    }

    #[test]
    fn the_list_names_each_host_and_where_ssh_goes() {
        assert_eq!(
            render(&rows(), false).unwrap(),
            "HOST     SSH             PORT  BLUT\n\
             gpu-box  me@gpu-box.lan  2222  /opt/blut\n\
             lab      lab                -  blut\n"
        );
        assert!(
            render(&[], false)
                .unwrap()
                .starts_with("no hosts configured")
        );
        assert_eq!(
            render(&[], true).unwrap(),
            "{\n  \"schema\": \"blut.queue-hosts/v1\",\n  \"hosts\": []\n}\n"
        );
    }

    #[test]
    fn probes_add_a_verdict_column_and_json_field() {
        let mut rows = rows();
        rows[0].probe = Some(ProbeRow::Admit { grant: None });
        rows[1].probe = Some(ProbeRow::Hold {
            hold: vec![
                HoldReason::new("free_ram", HoldKind::Ambient)
                    .with_current(4.0)
                    .with_limit(">=", 12.0)
                    .with_unit("G")
                    .with_host("lab"),
            ],
        });
        let table = render(&rows, false).unwrap();
        let lines: Vec<&str> = table.lines().collect();
        assert!(lines[0].ends_with("  VERDICT"), "{table}");
        assert!(lines[1].ends_with("  admit"), "{table}");
        assert!(
            lines[2].ends_with("  hold: held by free_ram: 4G (limit >= 12G) on lab"),
            "{table}"
        );

        let json: serde_json::Value = serde_json::from_str(&render(&rows, true).unwrap()).unwrap();
        assert_eq!(json["schema"], HOSTS_SCHEMA);
        let json = &json["hosts"];
        assert_eq!(json[0]["name"], "gpu-box");
        assert_eq!(json[0]["ssh"], "me@gpu-box.lan");
        assert_eq!(json[0]["port"], 2222);
        assert_eq!(json[0]["probe"]["verdict"], "admit");
        assert_eq!(json[1]["probe"]["verdict"], "hold");
        assert_eq!(json[1]["probe"]["hold"][0]["rule"], "free_ram");
        assert!(json[1].get("port").is_none());

        rows[0].probe = Some(ProbeRow::Error {
            message: "ssh host gpu-box: unreachable".into(),
        });
        assert!(
            render(&rows, false)
                .unwrap()
                .contains("error: ssh host gpu-box: unreachable")
        );
    }
}
