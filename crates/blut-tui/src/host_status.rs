// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! This host as the scheduler sees it: the presence profile in force and its
//! caps (the status bar), and this node with the cluster it is in (the Node
//! view).
//!
//! Read-only. [`read`] calls the engine's own readers, the ones `blut host
//! show` and `blut node show` print from (`blut::broker::participation_view`,
//! `node_identity::recorded`, `history::read_speeds`, and with the `p2p`
//! feature the cluster membership and the peer registry). None of them writes
//! a file, chooses an identity or runs a probe, so a refresh can call it every
//! tick. Rendering is pure over [`HostStatus`], so tests draw fixed values.

use ratatui::{
    Frame,
    layout::Rect,
    text::{Line, Span},
    widgets::{Block, Borders, Paragraph, Wrap},
};

use crate::theme;

/// One peer this node knows of.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(not(feature = "p2p"), allow(dead_code))]
pub(crate) struct PeerRow {
    pub id: String,
    pub trust: String,
    /// What it advertised: cores, memory, GPU.
    pub caps: String,
    /// Tasks it finished and failed for this node.
    pub done: u64,
    pub failed: u64,
}

/// The cluster this node is in.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(not(feature = "p2p"), allow(dead_code))]
pub(crate) enum Cluster {
    /// Built without the mesh (`p2p` feature off).
    #[default]
    NoMesh,
    /// The mesh is built in but this machine joined no cluster.
    Single { peers: Vec<PeerRow> },
    /// A member: the seed it joined through, when, and the peers it knows.
    Member {
        seed: String,
        joined_at: String,
        listen: String,
        peers: Vec<PeerRow>,
    },
}

/// What [`read`] found.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct HostStatus {
    /// `blut host show`'s participation object; `None` when presence is off
    /// and nothing is applied.
    pub participation: Option<serde_json::Value>,
    /// This node's identity, if one is chosen.
    pub node: Option<String>,
    /// Its calibrated relative speed and when it was measured (unix ms).
    pub speed: Option<(f64, u64)>,
    pub cluster: Cluster,
    /// Why something could not be read, for the Node view.
    pub errors: Vec<String>,
}

/// Nothing read: what tests start from, so no test reads the real host.
pub(crate) fn none() -> HostStatus {
    HostStatus::default()
}

/// Read this host's status. Never writes.
pub(crate) fn read() -> HostStatus {
    let mut errors = Vec::new();
    let participation = blut::broker::participation_view();
    let node = match blut::broker::node_identity::recorded() {
        Ok(n) => n.map(|n| n.id),
        Err(e) => {
            errors.push(format!("node identity: {e}"));
            None
        }
    };
    let speed = match (&node, blut::broker::history::read_speeds()) {
        (Some(id), Ok(mut speeds)) => speeds.remove(id).map(|s| (s.speed, s.measured_unix_ms)),
        (_, Err(e)) => {
            errors.push(format!("node speeds: {e}"));
            None
        }
        (None, Ok(_)) => None,
    };
    let cluster = read_cluster(&mut errors);
    HostStatus {
        participation,
        node,
        speed,
        cluster,
        errors,
    }
}

#[cfg(not(feature = "p2p"))]
fn read_cluster(_errors: &mut Vec<String>) -> Cluster {
    Cluster::NoMesh
}

#[cfg(feature = "p2p")]
fn read_cluster(errors: &mut Vec<String>) -> Cluster {
    use blut::p2p::registry::PeerRegistry;
    let Ok(dir) = blut::paths::data_dir() else {
        return Cluster::Single { peers: Vec::new() };
    };
    let peers: Vec<PeerRow> = match PeerRegistry::load(&dir.join("p2p").join("peers.json")) {
        Ok(reg) => reg
            .list()
            .iter()
            .map(|p| {
                let c = &p.capabilities;
                PeerRow {
                    id: p.id.short(),
                    trust: format!("{:?}", p.trust).to_lowercase(),
                    caps: format!(
                        "{}c · {}G · {}",
                        c.cpu_cores,
                        c.memory_gib,
                        c.gpu_model.as_deref().unwrap_or("cpu-only")
                    ),
                    done: p.tasks_completed,
                    failed: p.tasks_failed,
                }
            })
            .collect(),
        Err(e) => {
            errors.push(format!("peer registry: {e}"));
            Vec::new()
        }
    };
    match blut::p2p::cluster::read_membership(&dir) {
        Ok(Some(m)) => Cluster::Member {
            seed: m.seed_node.clone().unwrap_or_else(|| m.seed.clone()),
            joined_at: m.joined_at.clone(),
            listen: m.listen.clone(),
            peers,
        },
        Ok(None) => Cluster::Single { peers },
        Err(e) => {
            errors.push(format!("cluster membership: {e}"));
            Cluster::Single { peers }
        }
    }
}

// ── the status bar ──────────────────────────────────────────────────

/// A byte count as `12G` / `512M`, or the text as it is.
fn bytes(raw: &str) -> String {
    match raw.parse::<u64>() {
        Ok(n) if n >= 1 << 30 => format!("{:.0}G", n as f64 / (1u64 << 30) as f64),
        Ok(n) if n >= 1 << 20 => format!("{}M", n >> 20),
        _ => raw.to_string(),
    }
}

/// The caps the profile in force wants, as `CPUQuota=… MemoryHigh=…
/// MemoryMax=…`; `no caps` when it sets none.
fn caps(p: &serde_json::Value) -> String {
    let Some(wanted) = p["wanted"].as_object() else {
        return "no caps".into();
    };
    let shown: Vec<String> = ["CPUQuota", "MemoryHigh", "MemoryMax"]
        .iter()
        .filter_map(|k| {
            wanted
                .get(*k)
                .and_then(|v| v.as_str())
                .map(|v| format!("{k}={}", bytes(v)))
        })
        .collect();
    if shown.is_empty() {
        "no caps".into()
    } else {
        shown.join(" ")
    }
}

/// The status bar: the presence state and profile in force (and the trigger
/// that chose it), who has the GPU (`gpu`, from `presence show --json`; see
/// `gpu_view::GpuView::segment`), the caps it wants, and what is pending or
/// frozen.
pub(crate) fn status_line(h: &HostStatus, gpu: Option<Span<'static>>) -> Line<'static> {
    let Some(p) = &h.participation else {
        let mut spans = vec![
            Span::styled(" presence ", theme::label()),
            Span::styled("off", theme::dim()),
            Span::styled(
                " · no [presence] in the broker config, no caps applied",
                theme::dim(),
            ),
        ];
        if let Some(gpu) = gpu {
            spans.push(Span::styled(" · ", theme::label()));
            spans.push(gpu);
        }
        return Line::from(spans);
    };
    let text = |v: &serde_json::Value| v.as_str().unwrap_or("-").to_string();
    let mut spans = vec![Span::styled(" presence ", theme::label())];
    let state = p["state"].as_str().unwrap_or("unknown");
    spans.push(Span::styled(state.to_string(), theme::highlight()));
    if p["source"].as_str() == Some("override") {
        spans.push(Span::styled(" (override)", theme::dim()));
    }
    spans.push(Span::styled(" · profile ", theme::label()));
    spans.push(Span::styled(text(&p["profile"]), theme::highlight()));
    if let Some(trigger) = p["trigger"]["trigger"].as_str()
        && p["rule"]["by"].as_str().is_none_or(|by| by == "trigger")
    {
        spans.push(Span::styled(
            format!(" (trigger {trigger})"),
            theme::warning(),
        ));
    }
    // Which rule chose the profile (P16), unless it is presence detection,
    // the trigger or the override named above.
    match (p["rule"]["by"].as_str(), p["rule"]["why"].as_str()) {
        (Some("detection" | "trigger" | "override") | None, _) => {}
        (Some(by), why) => spans.push(Span::styled(
            format!(" (by {by}: {})", why.unwrap_or("-")),
            theme::warning(),
        )),
    }
    if let Some(gpu) = gpu {
        spans.push(Span::styled(" · ", theme::label()));
        spans.push(gpu);
    }
    spans.push(Span::styled(" · ", theme::label()));
    spans.push(Span::styled(caps(p), theme::normal()));
    if let Some(cap) = p["pending_memory_max"].as_u64() {
        spans.push(Span::styled(
            format!(
                " · pending MemoryMax={} (batch frozen until it fits)",
                bytes(&cap.to_string())
            ),
            theme::warning(),
        ));
    }
    let frozen = p["frozen"].as_u64().unwrap_or(0);
    if frozen > 0 {
        spans.push(Span::styled(
            format!(" · {frozen} frozen"),
            theme::warning(),
        ));
    }
    if p["errors"].as_array().is_some_and(|e| !e.is_empty()) {
        spans.push(Span::styled(
            " · cap errors (blut host show)",
            theme::error(),
        ));
    }
    Line::from(spans)
}

// ── the Node view ───────────────────────────────────────────────────

fn peer_lines(peers: &[PeerRow], lines: &mut Vec<Line<'static>>) {
    if peers.is_empty() {
        lines.push(Line::from(Span::styled(
            "  no peers on record",
            theme::dim(),
        )));
        return;
    }
    lines.push(Line::from(Span::styled(
        format!(
            "  {:<14} {:<11} {:<28} {}",
            "peer", "trust", "advertised", "tasks done/failed"
        ),
        theme::dim(),
    )));
    for p in peers {
        lines.push(Line::from(Span::styled(
            format!(
                "  {:<14} {:<11} {:<28} {}/{}",
                p.id, p.trust, p.caps, p.done, p.failed
            ),
            theme::normal(),
        )));
    }
}

/// The Node view: this node's identity and speed, what it runs now, and the
/// cluster it is in.
pub(crate) fn draw_node(f: &mut Frame<'_>, area: Rect, h: &HostStatus, running: usize) {
    let mut lines: Vec<Line<'static>> = Vec::new();
    let row = |k: &str, v: String| {
        Line::from(vec![
            Span::styled(format!("  {k:<10}"), theme::label()),
            Span::styled(v, theme::normal()),
        ])
    };
    lines.push(Line::from(Span::styled("This node", theme::heading())));
    lines.push(row(
        "node",
        h.node
            .clone()
            .unwrap_or_else(|| "none chosen yet (blut node show chooses one)".into()),
    ));
    lines.push(row(
        "speed",
        match h.speed {
            Some((s, _)) => format!("{s:.2}× the reference"),
            None => "not calibrated (blut node calibrate)".into(),
        },
    ));
    lines.push(row(
        "running",
        format!("{running} job{}", if running == 1 { "" } else { "s" }),
    ));
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled("Cluster", theme::heading())));
    match &h.cluster {
        Cluster::NoMesh => {
            lines.push(row(
                "cluster",
                "single node (this build has no mesh)".into(),
            ));
        }
        Cluster::Single { peers } => {
            lines.push(row("cluster", "single node (joined no cluster)".into()));
            if !peers.is_empty() {
                peer_lines(peers, &mut lines);
            }
        }
        Cluster::Member {
            seed,
            joined_at,
            listen,
            peers,
        } => {
            lines.push(row("seed", seed.clone()));
            lines.push(row("joined", joined_at.clone()));
            lines.push(row("listens", listen.clone()));
            peer_lines(peers, &mut lines);
            lines.push(Line::from(Span::styled(
                "  live load of each node: blut cluster status",
                theme::dim(),
            )));
        }
    }
    for e in &h.errors {
        lines.push(Line::from(Span::styled(format!("  {e}"), theme::error())));
    }
    let block = Block::default()
        .title(Span::styled(" Node (b back) ", theme::title()))
        .border_style(theme::dim())
        .borders(Borders::ALL);
    f.render_widget(
        Paragraph::new(lines)
            .block(block)
            .wrap(Wrap { trim: false }),
        area,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::{Terminal, backend::TestBackend};
    use serde_json::json;

    fn text(line: &Line<'_>) -> String {
        line.spans.iter().map(|s| s.content.as_ref()).collect()
    }

    fn rendered(h: &HostStatus, running: usize) -> String {
        let mut t = Terminal::new(TestBackend::new(90, 20)).unwrap();
        t.draw(|f| draw_node(f, f.area(), h, running)).unwrap();
        let buf = t.backend().buffer().clone();
        (0..buf.area.height)
            .map(|y| {
                (0..buf.area.width)
                    .map(|x| buf[(x, y)].symbol().to_string())
                    .collect::<String>()
                    .trim_end()
                    .to_string()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn the_status_bar_says_presence_is_off_when_it_is() {
        assert_eq!(
            text(&status_line(&none(), None)),
            " presence off · no [presence] in the broker config, no caps applied"
        );
    }

    #[test]
    fn the_status_bar_shows_profile_trigger_caps_and_pending() {
        let h = HostStatus {
            participation: Some(json!({
                "profile": "game",
                "state": "present",
                "source": "live",
                "wanted": {
                    "CPUQuota": "200%",
                    "CPUWeight": "20",
                    "MemoryHigh": "6442450944",
                    "MemoryMax": "8589934592"
                },
                "pending_memory_max": 8589934592u64,
                "frozen": 2,
                "errors": [],
                "trigger": {"trigger": "steam", "since_unix_ms": 1, "why": "x"}
            })),
            ..none()
        };
        assert_eq!(
            text(&status_line(&h, None)),
            " presence present · profile game (trigger steam) · CPUQuota=200% \
             MemoryHigh=6G MemoryMax=8G · pending MemoryMax=8G (batch frozen until it fits) \
             · 2 frozen"
        );
    }

    #[test]
    fn the_status_bar_names_a_window_or_mode_that_chose_the_profile() {
        let h = HostStatus {
            participation: Some(json!({
                "profile": "present", "state": "away", "source": "live",
                "wanted": {}, "frozen": 0, "errors": [],
                "trigger": {"trigger": "steam", "since_unix_ms": 1, "why": "x"},
                "rule": {"by": "window", "why": "window work (mon-fri 09:00-17:00): the desktop first (present profile, paused)"}
            })),
            ..none()
        };
        assert_eq!(
            text(&status_line(&h, None)),
            " presence away · profile present (by window: window work (mon-fri 09:00-17:00): \
             the desktop first (present profile, paused)) · no caps"
        );
    }

    #[test]
    fn an_override_and_a_profile_without_caps() {
        let h = HostStatus {
            participation: Some(json!({
                "profile": "away", "state": "away", "source": "override",
                "wanted": {}, "frozen": 0, "errors": []
            })),
            ..none()
        };
        assert_eq!(
            text(&status_line(&h, None)),
            " presence away (override) · profile away · no caps"
        );
    }

    #[test]
    fn a_node_without_a_mesh_is_a_single_node() {
        let h = HostStatus {
            node: Some("host-0123abcd".into()),
            speed: Some((1.25, 0)),
            ..none()
        };
        let screen = rendered(&h, 2);
        assert!(screen.contains("node      host-0123abcd"), "{screen}");
        assert!(screen.contains("speed     1.25× the reference"), "{screen}");
        assert!(screen.contains("running   2 jobs"), "{screen}");
        assert!(
            screen.contains("cluster   single node (this build has no mesh)"),
            "{screen}"
        );
    }

    #[test]
    fn an_uncalibrated_node_says_how_to_calibrate() {
        let screen = rendered(&none(), 0);
        assert!(
            screen.contains("not calibrated (blut node calibrate)"),
            "{screen}"
        );
        assert!(screen.contains("none chosen yet"), "{screen}");
    }

    #[test]
    fn a_member_lists_its_seed_and_peers() {
        let h = HostStatus {
            node: Some("host-a".into()),
            cluster: Cluster::Member {
                seed: "host-seed".into(),
                joined_at: "2026-12-20T10:00:00Z".into(),
                listen: "0.0.0.0:9320".into(),
                peers: vec![PeerRow {
                    id: "peer·c3d4".into(),
                    trust: "registered".into(),
                    caps: "16c · 32G · cpu-only".into(),
                    done: 7,
                    failed: 1,
                }],
            },
            ..none()
        };
        let screen = rendered(&h, 0);
        assert!(screen.contains("seed      host-seed"), "{screen}");
        assert!(screen.contains("peer·c3d4"), "{screen}");
        assert!(screen.contains("registered"), "{screen}");
        assert!(screen.contains("7/1"), "{screen}");
        assert!(screen.contains("blut cluster status"), "{screen}");
        assert!(!screen.contains("single node"), "{screen}");
    }
}
