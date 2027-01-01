// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut status`: one screen of what this machine is doing — the queue,
//! presence and its caps, this node, the cluster it joined, and the jobs
//! running now. Read-only, and each part is best effort: a part that cannot
//! be read says why instead of failing the whole screen.

use serde::Serialize;

/// Schema of `blut status --json`.
pub(crate) const STATUS_SCHEMA: &str = "blut.status/v1";

/// Arguments of `blut status`.
#[derive(clap::Args, Debug)]
pub(crate) struct StatusArgs {
    /// Print JSON (schema `blut.status/v1`).
    #[arg(long)]
    json: bool,
}

/// The `blut.status/v1` payload.
#[derive(Debug, Serialize)]
struct Status {
    queue: Part<QueuePart>,
    presence: Part<PresencePart>,
    node: Part<NodePart>,
    cluster: Part<ClusterPart>,
    running: Part<Vec<RunningJob>>,
}

/// One part of the screen: its value, or why it could not be read.
#[derive(Debug, Serialize)]
#[serde(untagged)]
enum Part<T> {
    Ok(T),
    Err { error: String },
}

impl<T> Part<T> {
    fn of(result: anyhow::Result<T>) -> Self {
        match result {
            Ok(value) => Part::Ok(value),
            Err(e) => Part::Err {
                error: format!("{e:#}"),
            },
        }
    }
}

#[derive(Debug, Serialize)]
struct QueuePart {
    queued: usize,
    running: usize,
    paused: usize,
}

#[derive(Debug, Serialize)]
struct PresencePart {
    configured: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    state: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    profile: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    caps: Option<String>,
    /// The rule that chose the profile and why (P16).
    #[serde(skip_serializing_if = "Option::is_none")]
    rule: Option<serde_json::Value>,
}

#[derive(Debug, Serialize)]
struct NodePart {
    node: String,
    host: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    speed: Option<f64>,
}

#[derive(Debug, Serialize)]
struct ClusterPart {
    /// Whether this build can join a cluster at all.
    supported: bool,
    joined: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    joined_at: Option<String>,
}

#[derive(Debug, Serialize)]
struct RunningJob {
    id: String,
    state: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    recipe: Option<String>,
}

fn queue_part() -> anyhow::Result<QueuePart> {
    use blut_types::queue::JobQueueState;
    let snap = crate::queue::snapshot_with(crate::queue::SnapshotOptions::new())
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let count = |s: JobQueueState| snap.jobs.iter().filter(|j| j.state == s).count();
    Ok(QueuePart {
        queued: count(JobQueueState::Queued),
        running: count(JobQueueState::Running),
        paused: count(JobQueueState::Paused),
    })
}

fn presence_part() -> anyhow::Result<PresencePart> {
    let cfg = crate::config::broker::load()?;
    if !cfg.presence.is_enabled() {
        return Ok(PresencePart {
            configured: false,
            state: None,
            source: None,
            profile: None,
            caps: None,
            rule: None,
        });
    }
    let dir = crate::paths::locate_admission_state_dir()?;
    let now = crate::broker::presence::now_unix_ms();
    let eff = crate::broker::presence::effective(&dir, &cfg.presence, now);
    let (name, profile) = eff.profile(&cfg.presence);
    Ok(PresencePart {
        configured: true,
        state: Some(eff.state.to_string()),
        source: Some(eff.source.to_string()),
        profile: Some(name.to_string()),
        caps: Some(super::host::presence::describe_profile(profile)),
        rule: Some(eff.choice.json()),
    })
}

fn node_part() -> anyhow::Result<NodePart> {
    let identity =
        crate::broker::node_identity::local().map_err(|e| anyhow::anyhow!("node identity: {e}"))?;
    let speed = crate::broker::history::read_speeds()
        .map_err(|e| anyhow::anyhow!("node speeds: {e}"))?
        .remove(&identity.id)
        .map(|s| s.speed);
    Ok(NodePart {
        node: identity.id,
        host: crate::host_identity::hostname(),
        speed,
    })
}

#[cfg(feature = "p2p")]
fn cluster_part() -> anyhow::Result<ClusterPart> {
    let data_dir = crate::paths::data_dir().map_err(|e| anyhow::anyhow!("{e}"))?;
    let m = crate::p2p::cluster::read_membership(&data_dir).map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok(ClusterPart {
        supported: true,
        joined: m.is_some(),
        seed: m.as_ref().map(|m| m.seed.clone()),
        joined_at: m.map(|m| m.joined_at),
    })
}

#[cfg(not(feature = "p2p"))]
fn cluster_part() -> anyhow::Result<ClusterPart> {
    Ok(ClusterPart {
        supported: false,
        joined: false,
        seed: None,
        joined_at: None,
    })
}

fn running_part() -> anyhow::Result<Vec<RunningJob>> {
    use crate::jobs::JobState;
    Ok(crate::jobs::list_jobs()?
        .into_iter()
        .filter(|j| {
            matches!(
                j.state,
                JobState::Running | JobState::Queued | JobState::Paused
            )
        })
        .map(|j| RunningJob {
            recipe: super::runs::job_recipe(&j),
            state: j.state.as_str().to_string(),
            id: j.id,
        })
        .collect())
}

/// Run `blut status`.
pub(crate) async fn run(_reg: &crate::framework::Catalog, args: StatusArgs) -> anyhow::Result<()> {
    let status = tokio::task::spawn_blocking(|| Status {
        queue: Part::of(queue_part()),
        presence: Part::of(presence_part()),
        node: Part::of(node_part()),
        cluster: Part::of(cluster_part()),
        running: Part::of(running_part()),
    })
    .await?;
    if args.json {
        super::json_out::emit(STATUS_SCHEMA, &status)
    } else {
        print!("{}", text(&status));
        Ok(())
    }
}

fn line<T>(out: &mut String, label: &str, part: &Part<T>, f: impl Fn(&T) -> String) {
    let value = match part {
        Part::Ok(v) => f(v),
        Part::Err { error } => format!("unknown ({error})"),
    };
    out.push_str(&format!("{label:<9}{value}\n"));
}

fn text(s: &Status) -> String {
    let mut out = String::new();
    line(&mut out, "queue", &s.queue, |q| {
        format!(
            "{} running, {} queued, {} paused",
            q.running, q.queued, q.paused
        )
    });
    line(&mut out, "presence", &s.presence, |p| {
        match (&p.state, &p.profile) {
            (Some(state), Some(profile)) => {
                let rule = p.rule.as_ref().map_or_else(String::new, |r| {
                    format!(
                        " by {} ({})",
                        r["by"].as_str().unwrap_or("-"),
                        r["why"].as_str().unwrap_or("-")
                    )
                });
                format!(
                    "{state} ({}), profile {profile}{rule}: {}",
                    p.source.as_deref().unwrap_or("-"),
                    p.caps.as_deref().unwrap_or("-")
                )
            }
            _ => "off (no [presence] in the broker config)".to_string(),
        }
    });
    line(&mut out, "node", &s.node, |n| match n.speed {
        Some(speed) => format!("{} on {}, speed {speed:.2}", n.node, n.host),
        None => format!(
            "{} on {}, not calibrated (`blut node calibrate`)",
            n.node, n.host
        ),
    });
    line(&mut out, "cluster", &s.cluster, |c| {
        match (c.supported, c.joined, &c.seed) {
            (false, _, _) => "not available in this build".to_string(),
            (true, true, Some(seed)) => format!(
                "joined through {seed} at {}",
                c.joined_at.as_deref().unwrap_or("?")
            ),
            _ => "not in a cluster (`blut cluster join ADDR@PUBKEY`)".to_string(),
        }
    });
    match &s.running {
        Part::Ok(jobs) if jobs.is_empty() => out.push_str("jobs     none running\n"),
        Part::Ok(jobs) => {
            out.push_str("jobs\n");
            for j in jobs {
                out.push_str(&format!(
                    "  {:<25} {:<8} {}\n",
                    j.id,
                    j.state,
                    j.recipe.as_deref().unwrap_or("-")
                ));
            }
        }
        Part::Err { error } => out.push_str(&format!("jobs     unknown ({error})\n")),
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Status {
        Status {
            queue: Part::Ok(QueuePart {
                queued: 2,
                running: 1,
                paused: 0,
            }),
            presence: Part::Ok(PresencePart {
                configured: true,
                state: Some("away".into()),
                source: Some("live".into()),
                profile: Some("away".into()),
                caps: Some("caps batch at cpu 8".into()),
                rule: Some(serde_json::json!({
                    "by": "detection",
                    "why": "idle 900s",
                })),
            }),
            node: Part::Ok(NodePart {
                node: "host-0011".into(),
                host: "box".into(),
                speed: Some(1.5),
            }),
            cluster: Part::Err {
                error: "no data dir".into(),
            },
            running: Part::Ok(vec![RunningJob {
                id: "20261221-000000-abcdef".into(),
                state: "running".into(),
                recipe: Some("train".into()),
            }]),
        }
    }

    #[test]
    fn the_screen_names_every_part_and_says_why_one_is_missing() {
        let text = text(&sample());
        assert_eq!(
            text,
            "queue    1 running, 2 queued, 0 paused\n\
             presence away (live), profile away by detection (idle 900s): caps batch at cpu 8\n\
             node     host-0011 on box, speed 1.50\n\
             cluster  unknown (no data dir)\n\
             jobs\n  20261221-000000-abcdef    running  train\n"
        );
    }

    #[test]
    fn the_json_has_one_member_per_part() {
        let value = serde_json::to_value(sample()).unwrap();
        for key in ["queue", "presence", "node", "cluster", "running"] {
            assert!(value.get(key).is_some(), "{key}: {value}");
        }
        assert_eq!(value["cluster"]["error"], "no data dir");
        assert_eq!(value["queue"]["running"], 1);
        assert_eq!(STATUS_SCHEMA, "blut.status/v1");
    }
}
