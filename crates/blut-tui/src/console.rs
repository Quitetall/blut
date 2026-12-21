// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! BLUT engine console — the home dashboard.
//!
//! This is the redesigned TUI surface: not a training cockpit (that moved to
//! the cookbook), but mission control for the BLUT ENGINE — the symmetric mesh,
//! the typed DAG executing, the memory-admission broker, the DP privacy ledger, the
//! content-addressed cache, and the fail-closed clinical governance.
//!
//! [`ConsoleModel`] is the data; [`draw_console`] renders the at-a-glance home:
//! a status strip (the six numbers that matter), the plan pipeline, and a row of
//! instruments, over a governance footer. The model is populated by loaders from
//! the artifacts the engine already writes (`status.jsonl`, the peer registry,
//! the privacy ledger, the broker footprint), starting from the empty
//! [`ConsoleModel::idle`]; `ConsoleModel::demo` is a test-only showcase.

use std::collections::HashMap;
use std::path::Path;

use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph};

use crate::theme;
use blut::framework::status::{HostedEvent, StageEvent};

/// Which console surface is shown: the at-a-glance home, or a full-screen
/// drill-down for one instrument. Switched by the number keys.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ConsoleTab {
    #[default]
    Home,
    Plan,
    Mesh,
    Broker,
    Privacy,
    Cache,
    Recipes,
    Build,
}

impl ConsoleTab {
    const ALL: [ConsoleTab; 8] = [
        ConsoleTab::Home,
        ConsoleTab::Plan,
        ConsoleTab::Mesh,
        ConsoleTab::Broker,
        ConsoleTab::Privacy,
        ConsoleTab::Cache,
        ConsoleTab::Recipes,
        ConsoleTab::Build,
    ];
    fn label(self) -> &'static str {
        match self {
            ConsoleTab::Home => "Home",
            ConsoleTab::Plan => "Plan",
            ConsoleTab::Mesh => "Mesh",
            ConsoleTab::Broker => "Broker",
            ConsoleTab::Privacy => "Privacy",
            ConsoleTab::Cache => "Cache",
            ConsoleTab::Recipes => "Recipes",
            ConsoleTab::Build => "Build",
        }
    }
    /// The tabs shown for `m`, in order: the Privacy tab only when there is
    /// a privacy ledger or a restricted corpus to show.
    pub(crate) fn visible(m: &ConsoleModel) -> Vec<ConsoleTab> {
        Self::ALL
            .iter()
            .copied()
            .filter(|t| *t != ConsoleTab::Privacy || m.has_privacy())
            .collect()
    }

    /// Map a digit to the tab shown at that position, else `None`.
    pub(crate) fn from_digit(c: char, m: &ConsoleModel) -> Option<ConsoleTab> {
        Self::visible(m)
            .get((c as u8).wrapping_sub(b'0') as usize)
            .copied()
    }
}

/// Coarse plan lifecycle phase. The full vocabulary is matched by the renderer;
/// the demo model only exercises `Running` — live loaders (a completed / failed
/// run) construct the rest.
#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Phase {
    Pending,
    Running,
    Succeeded,
    Failed,
}

/// A peer's local trust level (ADR 0079). `Registered` / `Trusted` are only
/// constructed by the `p2p` mesh loader, so a default build never builds them.
#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Trust {
    Anonymous,
    Registered,
    Trusted,
}

/// A node in the executing typed DAG. `Blocked` (a fail-closed gate refusal) is
/// rendered but not present in the demo — a live gate denial constructs it.
#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NodeState {
    Cached,
    Done,
    NotSelected,
    Running,
    Queued,
    Blocked,
}

pub struct MeshPeer {
    pub id: String,
    pub trust: Trust,
    pub caps: String,
    pub reputation: f64,
    pub is_self: bool,
}

pub struct DagNode {
    pub name: String,
    pub state: NodeState,
    pub note: String,
}

pub struct BrokerState {
    pub held_gib: u32,
    pub budget_gib: u32,
    pub top_stage: String,
    pub headroom_gib: u32,
}

pub struct CorpusBudget {
    pub name: String,
    pub eps_spent: f64,
    pub eps_budget: f64,
    /// `true` ⇒ Restricted/clinical: local-only, gradients never dispatch.
    pub restricted: bool,
}

pub struct CacheEvent {
    pub hit: bool,
    pub stage: String,
    pub hash: String,
    pub note: String,
}

/// The whole console state.
pub struct ConsoleModel {
    pub run_id: String,
    pub plan: String,
    pub phase: Phase,
    pub elapsed: String,
    pub stages_done: u32,
    pub stages_total: u32,
    pub mesh: Vec<MeshPeer>,
    pub dag: Vec<DagNode>,
    pub broker: BrokerState,
    pub corpora: Vec<CorpusBudget>,
    pub cache_hit_pct: u32,
    pub cache_mibs: u32,
    pub cache: Vec<CacheEvent>,
    pub gov_violations: u32,
}

impl ConsoleModel {
    /// Whether there is privacy data to show: a corpus with an ε budget (from
    /// the privacy ledger) or a restricted corpus. Without it the console
    /// shows no Privacy tab, panel or strip cell.
    pub fn has_privacy(&self) -> bool {
        !self.corpora.is_empty()
    }

    /// Whether a clinical (restricted) corpus is configured, or the
    /// governance gate refused something: only then the console shows the
    /// clinical hard-block footer.
    pub fn has_clinical(&self) -> bool {
        self.corpora.iter().any(|c| c.restricted) || self.gov_violations > 0
    }

    /// The model before any loader has data: no run, no peers, no budgets.
    /// This is what the console starts from, so every panel shows only what
    /// the loaders actually found on this machine.
    pub fn idle() -> Self {
        Self {
            run_id: "-".into(),
            plan: "no run yet".into(),
            phase: Phase::Pending,
            elapsed: "-".into(),
            stages_done: 0,
            stages_total: 0,
            mesh: Vec::new(),
            dag: Vec::new(),
            broker: BrokerState {
                held_gib: 0,
                budget_gib: 0,
                top_stage: "system".into(),
                headroom_gib: 0,
            },
            corpora: Vec::new(),
            cache_hit_pct: 0,
            cache_mibs: 0,
            cache: Vec::new(),
            gov_violations: 0,
        }
    }

    /// A representative showcase model with made-up numbers, for screenshots
    /// and render tests. Never the starting point of a live console: it showed
    /// a "running" plan, four mesh peers and a 73% cache hit rate on a machine
    /// with no jobs at all.
    #[cfg(test)]
    pub fn demo() -> Self {
        Self {
            run_id: "7e72347a".into(),
            plan: "train_joint · tier7".into(),
            phase: Phase::Running,
            elapsed: "04:12".into(),
            stages_done: 7,
            stages_total: 11,
            mesh: vec![
                MeshPeer {
                    id: "node·a1b2f9".into(),
                    trust: Trust::Trusted,
                    caps: "24c · 62G · RTX4090 · sched+worker".into(),
                    reputation: 0.98,
                    is_self: true,
                },
                MeshPeer {
                    id: "node·c3d4e7".into(),
                    trust: Trust::Registered,
                    caps: "16c · 32G · A100 · worker".into(),
                    reputation: 0.91,
                    is_self: false,
                },
                MeshPeer {
                    id: "node·e5f6a2".into(),
                    trust: Trust::Anonymous,
                    caps: "8c · 16G · cpu-only".into(),
                    reputation: 0.50,
                    is_self: false,
                },
                MeshPeer {
                    id: "pool·gpu×3".into(),
                    trust: Trust::Registered,
                    caps: "k8s BlutWorkerPool".into(),
                    reputation: 0.88,
                    is_self: false,
                },
            ],
            dag: vec![
                DagNode {
                    name: "codec_ready".into(),
                    state: NodeState::Cached,
                    note: "0cc92f50 · reused".into(),
                },
                DagNode {
                    name: "fed-shard".into(),
                    state: NodeState::Done,
                    note: "ab5c8b3f · 4 parts".into(),
                },
                DagNode {
                    name: "fed-local-train ×4".into(),
                    state: NodeState::Running,
                    note: "map fan-out · 3 done · σ 1.1".into(),
                },
                DagNode {
                    name: "fed-aggregate".into(),
                    state: NodeState::Queued,
                    note: "on initiator · min 2".into(),
                },
                DagNode {
                    name: "eval_codec_pccp".into(),
                    state: NodeState::Queued,
                    note: "gate: R ≥ 0.85".into(),
                },
            ],
            broker: BrokerState {
                held_gib: 35,
                budget_gib: 46,
                top_stage: "train_joint (SOAP)".into(),
                headroom_gib: 11,
            },
            corpora: vec![
                CorpusBudget {
                    name: "tuh-eeg · public".into(),
                    eps_spent: 5.8,
                    eps_budget: 10.0,
                    restricted: false,
                },
                CorpusBudget {
                    name: "internal-decoder".into(),
                    eps_spent: 3.9,
                    eps_budget: 5.0,
                    restricted: false,
                },
                CorpusBudget {
                    name: "clinical-tuab".into(),
                    eps_spent: 0.0,
                    eps_budget: 0.0,
                    restricted: true,
                },
            ],
            cache_hit_pct: 73,
            cache_mibs: 412,
            cache: vec![
                CacheEvent {
                    hit: true,
                    stage: "materialize_windows".into(),
                    hash: "0cc92f50".into(),
                    note: "reused".into(),
                },
                CacheEvent {
                    hit: true,
                    stage: "snn_controller".into(),
                    hash: "ab5c8b3f".into(),
                    note: "reused".into(),
                },
                CacheEvent {
                    hit: false,
                    stage: "train_joint".into(),
                    hash: "7e72347a".into(),
                    note: "ran 4.2s".into(),
                },
                CacheEvent {
                    hit: false,
                    stage: "fed-local-train[2]".into(),
                    hash: "4bf74e0c".into(),
                    note: "412 MiB/s".into(),
                },
            ],
            gov_violations: 0,
        }
    }

    /// Overlay REAL DAG / cache / phase state parsed from a run's
    /// `status.jsonl` (the host-tagged `HostedEvent` stream, D5). Malformed
    /// lines are skipped; a missing/unreadable file leaves the model untouched
    /// (so a live run replaces the demo DAG while the mesh/broker/ε panels keep
    /// their loaders' data — those land next). Returns whether it applied.
    pub fn apply_status_jsonl(&mut self, path: &Path) -> bool {
        let Ok(text) = std::fs::read_to_string(path) else {
            return false;
        };
        // Latest lifecycle state per node index (later events win).
        let mut nodes: HashMap<u32, DagNode> = HashMap::new();
        let mut cache: Vec<CacheEvent> = Vec::new();
        let (mut hits, mut ran) = (0u32, 0u32);
        let mut any_fail = false;

        let short = |hex: &str| hex.chars().take(8).collect::<String>();
        let set = |nodes: &mut HashMap<u32, DagNode>, idx, name: String, st, note: String| {
            nodes.insert(
                idx,
                DagNode {
                    name,
                    state: st,
                    note,
                },
            );
        };

        for line in text.lines() {
            let Ok(h) = serde_json::from_str::<HostedEvent>(line) else {
                continue;
            };
            match h.event {
                StageEvent::StageBegin {
                    node_idx,
                    stage_name,
                    input_hash,
                    ..
                } => set(
                    &mut nodes,
                    node_idx,
                    stage_name,
                    NodeState::Running,
                    format!("{} · running", short(&input_hash.to_hex())),
                ),
                StageEvent::StageEnd {
                    node_idx,
                    stage_name,
                    content_id,
                    legacy_output_hash,
                    elapsed,
                } => {
                    ran += 1;
                    let observed = content_id.map(|id| id.to_hex());
                    let display = observed
                        .as_deref()
                        .map(short)
                        .or_else(|| {
                            legacy_output_hash
                                .map(|hash| format!("legacy:{}", short(&hash.to_hex())))
                        })
                        .unwrap_or_else(|| "unknown".into());
                    cache.push(CacheEvent {
                        hit: false,
                        stage: stage_name.clone(),
                        hash: display.clone(),
                        note: format!("ran {:.1}s", elapsed.as_secs_f64()),
                    });
                    set(&mut nodes, node_idx, stage_name, NodeState::Done, display);
                }
                StageEvent::StageSkipped {
                    node_idx,
                    stage_name,
                    invocation_key,
                    content_id,
                    ..
                } => {
                    let observed = content_id.map(|id| id.to_hex());
                    hits += 1;
                    let display = observed
                        .as_deref()
                        .map(short)
                        .unwrap_or_else(|| format!("inv:{}", short(&invocation_key.to_hex())));
                    cache.push(CacheEvent {
                        hit: true,
                        stage: stage_name.clone(),
                        hash: display.clone(),
                        note: if observed.is_some() {
                            "reused".into()
                        } else {
                            "legacy identity unknown".into()
                        },
                    });
                    set(
                        &mut nodes,
                        node_idx,
                        stage_name,
                        NodeState::Cached,
                        observed.map_or_else(
                            || format!("{display} · invocation only"),
                            |_| format!("{display} · reused"),
                        ),
                    );
                }
                StageEvent::StageFailed {
                    node_idx,
                    stage_name,
                    error,
                    ..
                } => {
                    any_fail = true;
                    set(
                        &mut nodes,
                        node_idx,
                        stage_name,
                        NodeState::Blocked,
                        error.chars().take(28).collect(),
                    );
                }
                StageEvent::StagePruned {
                    node_idx,
                    stage_name,
                    reason,
                } => set(
                    &mut nodes,
                    node_idx,
                    stage_name,
                    NodeState::NotSelected,
                    reason.chars().take(28).collect(),
                ),
                StageEvent::StageBlocked {
                    node_idx,
                    stage_name,
                    resource,
                } => set(
                    &mut nodes,
                    node_idx,
                    stage_name,
                    NodeState::Queued,
                    format!("waiting · {resource:?}"),
                ),
                _ => {}
            }
        }

        if nodes.is_empty() {
            return false;
        }
        // Assemble in topological order (node_idx is the topo index).
        let mut idxs: Vec<u32> = nodes.keys().copied().collect();
        idxs.sort_unstable();
        self.dag = idxs
            .into_iter()
            .map(|i| nodes.remove(&i).unwrap())
            .collect();

        let running = self.dag.iter().any(|n| n.state == NodeState::Running);
        self.stages_total = self.dag.len() as u32;
        self.stages_done = self
            .dag
            .iter()
            .filter(|n| {
                matches!(
                    n.state,
                    NodeState::Done | NodeState::Cached | NodeState::NotSelected
                )
            })
            .count() as u32;
        self.phase = if any_fail {
            Phase::Failed
        } else if running {
            Phase::Running
        } else if self.stages_done == self.stages_total {
            Phase::Succeeded
        } else {
            Phase::Pending
        };

        // Keep the most recent cache events; hit rate from this run.
        let total = hits + ran;
        self.cache_hit_pct = (hits * 100).checked_div(total).unwrap_or(0).min(100);
        self.cache_mibs = 0; // throughput isn't in the event stream (yet)
        let keep = cache.len().saturating_sub(6);
        self.cache = cache.split_off(keep);
        true
    }

    /// Overlay the real broker memory-admission state: the box-fit budget
    /// (`MemTotal − floor`), the headroom the gate can still admit
    /// (`MemAvailable − floor`), and the held remainder. This is the memory-admission
    /// guarantee visualized. Names the top holder as the running stage, if any.
    pub fn apply_broker(&mut self) {
        use blut::broker::admission::DEFAULT_FLOOR_GIB;
        use blut::broker::probe::ResourceSnapshot;
        let snap = ResourceSnapshot::probe();
        if snap.mem_total_gb <= 0.0 {
            return; // probe unavailable (non-Linux) — keep the representative panel
        }
        let budget = (snap.mem_total_gb - DEFAULT_FLOOR_GIB).max(0.0);
        let headroom = (snap.mem_avail_gb - DEFAULT_FLOOR_GIB).max(0.0);
        let held = (budget - headroom).max(0.0);
        self.broker.budget_gib = budget.round() as u32;
        self.broker.headroom_gib = headroom.round() as u32;
        self.broker.held_gib = held.round() as u32;
        self.broker.top_stage = match self.dag.iter().find(|n| n.state == NodeState::Running) {
            Some(n) => format!("{} + system", n.name),
            None => "system".into(),
        };
    }

    /// Overlay the real symmetric mesh from the peer registry (`peers.json`),
    /// if present + non-empty. Peers only (the local node isn't in the
    /// registry). No-op when the `p2p` feature is off.
    #[cfg(feature = "p2p")]
    pub fn apply_mesh(&mut self) {
        use blut::p2p::registry::PeerRegistry;
        use blut::p2p::trust::TrustLevel;
        let Ok(dir) = blut::paths::data_dir() else {
            return;
        };
        let Ok(reg) = PeerRegistry::load(&dir.join("p2p").join("peers.json")) else {
            return;
        };
        let peers = reg.list();
        if peers.is_empty() {
            return;
        }
        self.mesh = peers
            .iter()
            .map(|p| {
                let trust = match p.trust {
                    TrustLevel::Trusted => Trust::Trusted,
                    TrustLevel::Registered => Trust::Registered,
                    TrustLevel::Anonymous => Trust::Anonymous,
                };
                let c = &p.capabilities;
                let gpu = c.gpu_model.as_deref().unwrap_or("cpu-only");
                MeshPeer {
                    id: p.id.short(),
                    trust,
                    caps: format!("{}c · {}G · {gpu}", c.cpu_cores, c.memory_gib),
                    reputation: p.reputation,
                    is_self: false,
                }
            })
            .collect();
    }

    /// Overlay the real per-corpus ε budgets from the privacy ledger
    /// (read-only — the chain is NOT verified here; enforcement is elsewhere).
    /// No-op when the `p2p` feature is off or the ledger is empty.
    #[cfg(feature = "p2p")]
    pub fn apply_privacy(&mut self) {
        use blut::p2p::privacy::PrivacyLedger;
        let Ok(dir) = blut::paths::data_dir() else {
            return;
        };
        let Ok(ledger) = PrivacyLedger::load_readonly(dir.join("p2p").join("privacy_ledger.json"))
        else {
            return;
        };
        let mut s = ledger.corpus_summaries();
        if s.is_empty() {
            return;
        }
        s.sort_by(|a, b| a.0.cmp(&b.0));
        self.corpora = s
            .into_iter()
            .map(|(name, spent, budget)| CorpusBudget {
                name,
                eps_spent: spent,
                eps_budget: budget,
                restricted: false,
            })
            .collect();
    }
}

// ── rendering helpers ─────────────────────────────────────────────────────

fn glyphs() -> (&'static str, &'static str, &'static str) {
    // (filled bar, empty bar, arrow) — ASCII fallback for dumb terminals.
    if theme::ascii_only() {
        ("#", "-", "->")
    } else {
        ("█", "░", "→")
    }
}

/// A colored proportion bar of `width` cells.
fn bar(frac: f64, width: usize, style: ratatui::style::Style) -> Vec<Span<'static>> {
    let (fill, empty, _) = glyphs();
    let f = (frac.clamp(0.0, 1.0) * width as f64).round() as usize;
    vec![
        Span::styled(fill.repeat(f), style),
        Span::styled(empty.repeat(width.saturating_sub(f)), theme::panel_border()),
    ]
}

fn panel(title: &str) -> Block<'static> {
    Block::default()
        .borders(Borders::ALL)
        .border_style(theme::panel_border())
        .title(Span::styled(format!(" {title} "), theme::label()))
}

fn node_marker(state: NodeState) -> Span<'static> {
    let (g, st) = match state {
        NodeState::Cached => ("✓", theme::verified()),
        NodeState::Done => ("•", theme::label()),
        NodeState::NotSelected => ("–", theme::panel_border()),
        NodeState::Running => ("⟳", theme::signal_bold()),
        NodeState::Queued => ("○", theme::panel_border()),
        NodeState::Blocked => ("⨯", theme::halt()),
    };
    let g = if theme::ascii_only() {
        match state {
            NodeState::Cached => "x",
            NodeState::Done => "*",
            NodeState::NotSelected => "-",
            NodeState::Running => "~",
            NodeState::Queued => "o",
            NodeState::Blocked => "!",
        }
    } else {
        g
    };
    Span::styled(g, st)
}

// ── the home dashboard ────────────────────────────────────────────────────

/// Render the console: the persistent status strip + tab bar + governance
/// footer, with the body being either the at-a-glance home or a full-screen
/// drill-down for `tab`.
pub fn draw_console(
    f: &mut Frame<'_>,
    area: Rect,
    m: &ConsoleModel,
    tab: ConsoleTab,
    builder: &super::builder::DagBuilder,
    palette: &[blut::framework::Ingredient],
    catalog: &[&'static blut::recipes::RecipeDef],
) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3), // status strip
            Constraint::Length(1), // tab bar
            Constraint::Min(8),    // body (home or drill-down)
            // The clinical footer only when a clinical corpus is configured.
            Constraint::Length(u16::from(m.has_clinical())),
        ])
        .split(area);
    // A tab that is not shown (Privacy without data) draws Home.
    let tab = if ConsoleTab::visible(m).contains(&tab) {
        tab
    } else {
        ConsoleTab::Home
    };

    draw_strip(f, rows[0], m);
    draw_tabbar(f, rows[1], tab, m);
    let body = rows[2];
    match tab {
        ConsoleTab::Home => {
            let b = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Min(9), Constraint::Min(8)])
                .split(body);
            draw_plan(f, b[0], m);
            draw_instruments(f, b[1], m);
        }
        ConsoleTab::Plan => draw_plan(f, body, m),
        ConsoleTab::Mesh => draw_mesh(f, body, m),
        ConsoleTab::Broker => draw_broker(f, body, m),
        ConsoleTab::Privacy => draw_privacy(f, body, m),
        ConsoleTab::Cache => draw_cache(f, body, m),
        ConsoleTab::Recipes => draw_recipes(f, body, catalog),
        ConsoleTab::Build => super::builder::draw_build(f, body, builder, palette),
    }
    if m.has_clinical() {
        draw_gov(f, rows[3], m);
    }
}

fn draw_tabbar(f: &mut Frame<'_>, area: Rect, active: ConsoleTab, m: &ConsoleModel) {
    let mut spans: Vec<Span<'static>> = vec![Span::raw(" ")];
    let tabs = ConsoleTab::visible(m);
    for (i, t) in tabs.iter().enumerate() {
        if i > 0 {
            spans.push(Span::styled(" · ", theme::panel_border()));
        }
        let cell = format!("{i} {}", t.label());
        if *t == active {
            spans.push(Span::styled(cell, theme::tab_active()));
        } else {
            spans.push(Span::styled(cell, theme::label()));
        }
    }
    spans.push(Span::styled(
        format!("   (0–{} switch)", tabs.len().saturating_sub(1)),
        theme::panel_border(),
    ));
    f.render_widget(Paragraph::new(Line::from(spans)), area);
}

fn draw_strip(f: &mut Frame<'_>, area: Rect, m: &ConsoleModel) {
    // The PRIVACY cell only when there is privacy data to show.
    let privacy = m.has_privacy();
    let n: u32 = if privacy { 6 } else { 5 };
    let all = Layout::default()
        .direction(Direction::Horizontal)
        .constraints(vec![Constraint::Ratio(1, n); n as usize])
        .split(area);
    // Index the cells as if all six were there; without privacy, cell 2 is
    // never drawn and 3.. move one left.
    let cell_at = |i: usize| -> Rect { if privacy || i < 2 { all[i] } else { all[i - 1] } };

    let (phase_txt, phase_style) = match m.phase {
        Phase::Running => ("Running", theme::signal_bold()),
        Phase::Succeeded => ("Succeeded", theme::verified()),
        Phase::Failed => ("Failed", theme::halt()),
        Phase::Pending => ("Pending", theme::label()),
    };
    let ready = m
        .mesh
        .iter()
        .filter(|p| p.trust != Trust::Anonymous)
        .count();
    let (eps_spent, eps_budget) = m
        .corpora
        .iter()
        .filter(|c| !c.restricted)
        .fold((0.0, 0.0), |(s, b), c| (s + c.eps_spent, b + c.eps_budget));
    let eps_rem = (eps_budget - eps_spent).max(0.0);

    let cell = |label: &str, value: Vec<Span<'static>>, sub: &str| {
        Paragraph::new(vec![
            Line::from(Span::styled(label.to_string(), theme::label())),
            Line::from(value),
            Line::from(Span::styled(sub.to_string(), theme::panel_border())),
        ])
        .block(
            Block::default()
                .borders(Borders::RIGHT)
                .border_style(theme::panel_border()),
        )
    };

    f.render_widget(
        cell(
            "PHASE",
            vec![Span::styled(phase_txt, phase_style)],
            &format!("{}/{} stages", m.stages_done, m.stages_total),
        ),
        cell_at(0),
    );
    f.render_widget(
        cell(
            "MESH",
            vec![
                Span::styled(m.mesh.len().to_string(), theme::metric()),
                Span::styled(" nodes", theme::label()),
            ],
            &format!("{ready} ready"),
        ),
        cell_at(1),
    );
    if privacy {
        f.render_widget(
            cell(
                "PRIVACY ε",
                vec![
                    Span::styled(format!("{eps_rem:.1}"), theme::metric()),
                    Span::styled(format!(" / {eps_budget:.0}"), theme::label()),
                ],
                "remaining",
            ),
            cell_at(2),
        );
    }
    f.render_widget(
        cell(
            "CACHE",
            vec![
                Span::styled(format!("{}", m.cache_hit_pct), theme::verified()),
                Span::styled("% hit", theme::label()),
            ],
            &format!("{} MiB/s", m.cache_mibs),
        ),
        cell_at(3),
    );
    f.render_widget(
        cell(
            "BROKER",
            vec![
                Span::styled(format!("{}", m.broker.headroom_gib), theme::metric()),
                Span::styled(" GiB", theme::label()),
            ],
            "memory-admission",
        ),
        cell_at(4),
    );
    let blocks_style = if m.gov_violations == 0 {
        theme::verified()
    } else {
        theme::halt()
    };
    f.render_widget(
        Paragraph::new(vec![
            Line::from(Span::styled("BLOCKS", theme::label())),
            Line::from(Span::styled(m.gov_violations.to_string(), blocks_style)),
            Line::from(Span::styled("fail-closed", theme::panel_border())),
        ]),
        cell_at(5),
    );
}

fn draw_plan(f: &mut Frame<'_>, area: Rect, m: &ConsoleModel) {
    let (_, _, arrow) = glyphs();
    // Pipeline chip line: name + state marker, arrow-joined.
    let mut pipeline: Vec<Span<'static>> = Vec::new();
    for (i, n) in m.dag.iter().enumerate() {
        if i > 0 {
            pipeline.push(Span::styled(format!("  {arrow}  "), theme::panel_border()));
        }
        pipeline.push(node_marker(n.state));
        pipeline.push(Span::raw(" "));
        let name_style = match n.state {
            NodeState::Running => theme::signal_bold(),
            NodeState::Cached => theme::verified(),
            NodeState::Blocked => theme::halt(),
            NodeState::NotSelected => theme::panel_border(),
            _ => theme::label(),
        };
        pipeline.push(Span::styled(n.name.clone(), name_style));
    }

    let mut lines = vec![Line::from(pipeline), Line::from("")];
    for n in &m.dag {
        let state_txt = match n.state {
            NodeState::Cached => "cache hit",
            NodeState::Done => "done",
            NodeState::NotSelected => "not selected",
            NodeState::Running => "running",
            NodeState::Queued => "queued",
            NodeState::Blocked => "blocked",
        };
        lines.push(Line::from(vec![
            Span::raw(" "),
            node_marker(n.state),
            Span::styled(format!(" {:<22}", n.name), theme::signal()),
            Span::styled(format!("{state_txt:<12}"), theme::label()),
            Span::styled(n.note.clone(), theme::panel_border()),
        ]));
    }

    let title = format!(
        "Plan · typed DAG   [{}]   run {} · {} · ✓ kind-checked before launch",
        m.plan, m.run_id, m.elapsed
    );
    f.render_widget(Paragraph::new(lines).block(panel(&title)), area);
}

fn draw_instruments(f: &mut Frame<'_>, area: Rect, m: &ConsoleModel) {
    let privacy = m.has_privacy();
    let n: u32 = if privacy { 4 } else { 3 };
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints(vec![Constraint::Ratio(1, n); n as usize])
        .split(area);
    draw_mesh(f, cols[0], m);
    draw_broker(f, cols[1], m);
    if privacy {
        draw_privacy(f, cols[2], m);
    }
    draw_cache(f, cols[n as usize - 1], m);
}

fn draw_mesh(f: &mut Frame<'_>, area: Rect, m: &ConsoleModel) {
    let mut lines = Vec::new();
    for p in &m.mesh {
        let (t, ts) = match p.trust {
            Trust::Trusted => ("trusted", theme::verified()),
            Trust::Registered => ("registd", theme::signal()),
            Trust::Anonymous => ("anon", theme::label()),
        };
        let mut id_line = vec![Span::styled(format!("{:<12}", p.id), theme::signal())];
        if p.is_self {
            id_line.push(Span::styled(" self", theme::verified()));
        }
        lines.push(Line::from(id_line));
        lines.push(Line::from(vec![
            Span::styled(format!(" {t:<8}"), ts),
            Span::styled(format!("rep {:.2} ", p.reputation), theme::panel_border()),
        ]));
        lines.push(Line::from(vec![Span::styled(
            format!(" {}", p.caps),
            theme::panel_border(),
        )]));
    }
    f.render_widget(Paragraph::new(lines).block(panel("Symmetric mesh")), area);
}

fn draw_broker(f: &mut Frame<'_>, area: Rect, m: &ConsoleModel) {
    let frac = m.broker.held_gib as f64 / m.broker.budget_gib.max(1) as f64;
    let lines = vec![
        Line::from(vec![
            Span::styled(format!("{}", m.broker.held_gib), theme::signal_bold()),
            Span::styled(
                format!(" / {} GiB box-fit", m.broker.budget_gib),
                theme::label(),
            ),
        ]),
        Line::from(bar(frac, 22, theme::signal())),
        Line::from(""),
        Line::from(vec![
            Span::styled("held  ", theme::label()),
            Span::styled(m.broker.top_stage.clone(), theme::panel_border()),
        ]),
        Line::from(vec![
            Span::styled("admits", theme::label()),
            Span::styled(
                format!("  {} GiB headroom", m.broker.headroom_gib),
                theme::panel_border(),
            ),
        ]),
        Line::from(""),
        Line::from(Span::styled(
            if theme::ascii_only() {
                "over-budget refused - estimate only"
            } else {
                "✓ over-budget refused — estimate only"
            },
            theme::verified(),
        )),
    ];
    f.render_widget(
        Paragraph::new(lines).block(panel("Broker · memory admission")),
        area,
    );
}

fn draw_privacy(f: &mut Frame<'_>, area: Rect, m: &ConsoleModel) {
    let mut lines = Vec::new();
    for c in &m.corpora {
        if c.restricted {
            lines.push(Line::from(Span::styled(c.name.clone(), theme::halt())));
            let x = if theme::ascii_only() { "!" } else { "⨯" };
            lines.push(Line::from(Span::styled(
                format!(" {x} Restricted · local-only"),
                theme::halt(),
            )));
            lines.push(Line::from(Span::styled(
                "   gradients never dispatch",
                theme::panel_border(),
            )));
        } else {
            let rem = (c.eps_budget - c.eps_spent).max(0.0);
            let frac = c.eps_spent / c.eps_budget.max(0.001);
            let bar_style = if rem < c.eps_budget * 0.25 {
                theme::amber()
            } else {
                theme::signal()
            };
            lines.push(Line::from(vec![
                Span::styled(format!("{:<17}", c.name), theme::label()),
                Span::styled(format!("ε {rem:.1}/{:.0}", c.eps_budget), theme::signal()),
            ]));
            lines.push(Line::from(bar(frac, 22, bar_style)));
        }
    }
    f.render_widget(
        Paragraph::new(lines).block(panel("Privacy ledger · ε")),
        area,
    );
}

fn draw_cache(f: &mut Frame<'_>, area: Rect, m: &ConsoleModel) {
    let mut lines = vec![
        Line::from(vec![
            Span::styled(format!("{}", m.cache_hit_pct), theme::verified()),
            Span::styled("% hit  ", theme::label()),
            Span::styled(format!("{} MiB/s", m.cache_mibs), theme::panel_border()),
        ]),
        Line::from(""),
    ];
    for e in &m.cache {
        let (tag, ts) = if e.hit {
            ("HIT ", theme::verified())
        } else {
            ("MISS", theme::amber())
        };
        lines.push(Line::from(vec![
            Span::styled(tag, ts),
            Span::styled(format!(" {:<16}", e.stage), theme::panel_border()),
        ]));
        lines.push(Line::from(vec![
            Span::styled(format!("     {} ", e.hash), theme::panel_border()),
            Span::styled(e.note.clone(), theme::label()),
        ]));
    }
    f.render_widget(
        Paragraph::new(lines).block(panel("Content-addressed cache")),
        area,
    );
}

/// The cookbook catalog: recipes grouped by `Course` (the culinary taxonomy —
/// DATA PREPARATION → PRETRAINING → TRAINING → … → USER), each recipe with its
/// I/O kinds + description. Read-only browse; the Build tab is where you compose
/// your own from ingredients.
fn draw_recipes(f: &mut Frame<'_>, area: Rect, catalog: &[&'static blut::recipes::RecipeDef]) {
    let arrow = if theme::ascii_only() { "->" } else { "→" };
    let mut lines: Vec<Line> = Vec::new();
    if catalog.is_empty() {
        lines.push(Line::from(Span::styled(
            " no recipes registered — this cookbook exposes ingredients only",
            theme::panel_border(),
        )));
    }
    // Course order = the lifecycle phase order; stable + exhaustive.
    let mut courses: Vec<blut::recipes::Course> = catalog.iter().map(|r| r.category).collect();
    courses.sort_by_key(|c| c.order());
    courses.dedup();
    for &course in &courses {
        lines.push(Line::from(Span::styled(
            format!(" {} ", course.label()),
            theme::signal_bold(),
        )));
        let mut recs: Vec<&&blut::recipes::RecipeDef> =
            catalog.iter().filter(|r| r.category == course).collect();
        recs.sort_by(|a, b| a.name.cmp(b.name));
        for r in recs {
            let inb = if r.input_kinds.is_empty() {
                "seed".to_string()
            } else {
                r.input_kinds.join("+")
            };
            lines.push(Line::from(vec![
                Span::styled(format!("   {:<26}", r.name), theme::signal()),
                Span::styled(
                    format!("{inb} {arrow} {:<14}", r.output_kind),
                    theme::panel_border(),
                ),
                Span::styled(
                    r.description
                        .split_whitespace()
                        .collect::<Vec<_>>()
                        .join(" ")
                        .chars()
                        .take(48)
                        .collect::<String>(),
                    theme::label(),
                ),
            ]));
        }
    }
    let title = format!(
        "Recipes · {} across {} courses",
        catalog.len(),
        courses.len()
    );
    f.render_widget(Paragraph::new(lines).block(panel(&title)), area);
}

fn draw_gov(f: &mut Frame<'_>, area: Rect, m: &ConsoleModel) {
    let shield = if theme::ascii_only() { "[#]" } else { "◈" };
    let line = Line::from(vec![
        Span::styled(
            format!(" {shield} CLINICAL HARD-BLOCK ENFORCED  "),
            theme::verified(),
        ),
        Span::styled(
            "Restricted/PHI local-only · weights + gradients never leave the box  ",
            theme::label(),
        ),
        Span::styled(
            format!("· {} violations ", m.gov_violations),
            if m.gov_violations == 0 {
                theme::verified()
            } else {
                theme::halt()
            },
        ),
        Span::styled("· ADR 0061·0080", theme::panel_border()),
    ]);
    f.render_widget(Paragraph::new(line), area);
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    #[test]
    fn demo_model_is_coherent() {
        let m = ConsoleModel::demo();
        assert_eq!(m.stages_total, 11);
        assert!(m.mesh.iter().any(|p| p.is_self));
        assert!(m.corpora.iter().any(|c| c.restricted), "a clinical corpus");
        assert_eq!(m.gov_violations, 0);
    }

    #[test]
    fn the_idle_console_shows_no_made_up_state() {
        // E2E regression: on a machine with no jobs the home view showed a
        // running `train_joint · tier7` plan, four mesh peers and a 73% cache
        // hit rate — the demo model, presented as live.
        let _theme = crate::theme::test_lock();
        theme::detect("always", "unicode");
        let m = ConsoleModel::idle();
        assert!(m.mesh.is_empty() && m.dag.is_empty() && m.corpora.is_empty());
        assert_eq!((m.stages_done, m.stages_total, m.cache_hit_pct), (0, 0, 0));
        let backend = TestBackend::new(120, 40);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| {
            draw_console(
                f,
                f.area(),
                &m,
                ConsoleTab::Home,
                &super::super::builder::DagBuilder::default(),
                &[],
                &[],
            )
        })
        .unwrap();
        let screen: String = term
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(screen.contains("no run yet"), "{screen}");
        for fake in ["train_joint", "tier7", "73%", "node·a1b2"] {
            assert!(
                !screen.contains(fake),
                "idle console shows demo data {fake:?}"
            );
        }
    }

    #[test]
    fn draws_without_panicking_at_several_sizes() {
        let _theme = crate::theme::test_lock();
        theme::detect("always", "unicode");
        let m = ConsoleModel::demo();
        for (w, h) in [(120u16, 40u16), (80, 30), (200, 60), (60, 24)] {
            let backend = TestBackend::new(w, h);
            let mut term = Terminal::new(backend).unwrap();
            term.draw(|f| {
                draw_console(
                    f,
                    f.area(),
                    &m,
                    ConsoleTab::Home,
                    &super::super::builder::DagBuilder::default(),
                    &[],
                    &[],
                )
            })
            .unwrap();
        }
    }

    #[test]
    fn applies_a_real_status_jsonl() {
        use blut::framework::artifact::{ArtifactContentId, ContentHash, InvocationKey};
        use std::time::Duration;
        let h = |e| HostedEvent::new(None, e);
        let lines = [
            h(StageEvent::StageSkipped {
                node_idx: 0,
                stage_name: "codec_ready".into(),
                invocation_key: InvocationKey::from_digest(ContentHash::of_bytes(b"a")),
                content_id: Some(ArtifactContentId::from_digest(ContentHash::of_bytes(
                    b"cached",
                ))),
                tier: None,
            }),
            h(StageEvent::StageBegin {
                node_idx: 1,
                stage_name: "train_joint".into(),
                input_hash: ContentHash::of_bytes(b"b"),
                input_content_ids: Vec::new(),
            }),
            h(StageEvent::StageEnd {
                node_idx: 1,
                stage_name: "train_joint".into(),
                content_id: Some(ArtifactContentId::from_digest(ContentHash::of_bytes(b"c"))),
                legacy_output_hash: None,
                elapsed: Duration::from_secs(4),
            }),
            h(StageEvent::StageBegin {
                node_idx: 2,
                stage_name: "eval".into(),
                input_hash: ContentHash::of_bytes(b"d"),
                input_content_ids: Vec::new(),
            }),
        ];
        let td = tempfile::tempdir().unwrap();
        let path = td.path().join("status.jsonl");
        let body: String = lines
            .iter()
            .map(|l| serde_json::to_string(l).unwrap() + "\n")
            .collect();
        std::fs::write(&path, body).unwrap();

        let mut m = ConsoleModel::demo();
        assert!(m.apply_status_jsonl(&path));
        // 3 nodes in topo order: cached, done, running.
        assert_eq!(m.dag.len(), 3);
        assert_eq!(m.dag[0].state, NodeState::Cached);
        assert_eq!(m.dag[1].state, NodeState::Done);
        assert_eq!(m.dag[2].state, NodeState::Running);
        assert_eq!(m.phase, Phase::Running, "a node is still running");
        assert_eq!(m.stages_done, 2);
        assert_eq!(m.stages_total, 3);
        // Cache: 1 hit (skipped) + 1 miss (ended) = 50%.
        assert_eq!(m.cache_hit_pct, 50);
    }

    #[test]
    fn legacy_cache_event_keeps_count_and_labels_invocation_domain() {
        use blut::framework::artifact::{ContentHash, InvocationKey};

        let invocation = InvocationKey::from_digest(ContentHash::of_bytes(b"legacy invocation"));
        let line = serde_json::json!({
            "kind": "stage_skipped",
            "node_idx": 0,
            "stage_name": "legacy_cached",
            "cache_key": invocation.to_hex()
        });
        let td = tempfile::tempdir().unwrap();
        let path = td.path().join("status.jsonl");
        std::fs::write(&path, format!("{line}\n")).unwrap();

        let mut model = ConsoleModel::demo();
        assert!(model.apply_status_jsonl(&path));
        assert_eq!(model.cache_hit_pct, 100);
        assert_eq!(model.cache.len(), 1);
        assert!(model.cache[0].hash.starts_with("inv:"));
        assert_eq!(model.cache[0].note, "legacy identity unknown");
    }

    #[test]
    fn control_prune_is_a_successful_accounted_stage() {
        use blut::framework::artifact::{ArtifactContentId, ContentHash};
        use std::time::Duration;

        let events = [
            HostedEvent::new(
                None,
                StageEvent::StageEnd {
                    node_idx: 0,
                    stage_name: "decision".into(),
                    content_id: Some(ArtifactContentId::from_digest(ContentHash::of_bytes(
                        b"decision",
                    ))),
                    legacy_output_hash: None,
                    elapsed: Duration::from_millis(1),
                },
            ),
            HostedEvent::new(
                None,
                StageEvent::StagePruned {
                    node_idx: 1,
                    stage_name: "guarded".into(),
                    reason: "condition false".into(),
                },
            ),
        ];
        let td = tempfile::tempdir().unwrap();
        let path = td.path().join("status.jsonl");
        let body = events
            .iter()
            .map(|event| serde_json::to_string(event).unwrap() + "\n")
            .collect::<String>();
        std::fs::write(&path, body).unwrap();

        let mut model = ConsoleModel::demo();
        assert!(model.apply_status_jsonl(&path));
        assert_eq!(model.dag[1].state, NodeState::NotSelected);
        assert_eq!((model.stages_done, model.stages_total), (2, 2));
        assert_eq!(model.phase, Phase::Succeeded);
        assert_eq!(model.cache_hit_pct, 0);
        assert_eq!(model.cache.len(), 1, "the pruned stage adds no cache event");
    }

    #[test]
    fn missing_status_jsonl_is_a_noop() {
        let mut m = ConsoleModel::demo();
        let before = m.dag.len();
        assert!(!m.apply_status_jsonl(Path::new("/no/such/status.jsonl")));
        assert_eq!(m.dag.len(), before, "demo model untouched");
    }

    #[test]
    fn every_tab_draws_without_panicking() {
        let _theme = crate::theme::test_lock();
        theme::detect("always", "unicode");
        let m = ConsoleModel::demo();
        for tab in ConsoleTab::ALL {
            let backend = TestBackend::new(120, 40);
            let mut term = Terminal::new(backend).unwrap();
            term.draw(|f| {
                draw_console(
                    f,
                    f.area(),
                    &m,
                    tab,
                    &super::super::builder::DagBuilder::default(),
                    &[],
                    &[],
                )
            })
            .unwrap();
        }
    }

    #[test]
    fn from_digit_maps_the_tabs_shown() {
        // With privacy data: all eight tabs, 0–7.
        let m = ConsoleModel::demo();
        assert_eq!(ConsoleTab::from_digit('0', &m), Some(ConsoleTab::Home));
        assert_eq!(ConsoleTab::from_digit('2', &m), Some(ConsoleTab::Mesh));
        assert_eq!(ConsoleTab::from_digit('4', &m), Some(ConsoleTab::Privacy));
        assert_eq!(ConsoleTab::from_digit('5', &m), Some(ConsoleTab::Cache));
        assert_eq!(ConsoleTab::from_digit('7', &m), Some(ConsoleTab::Build));
        assert_eq!(ConsoleTab::from_digit('8', &m), None);
        assert_eq!(ConsoleTab::from_digit('x', &m), None);
        // Without: no Privacy tab, 0–6, and the digits close up.
        let idle = ConsoleModel::idle();
        assert_eq!(ConsoleTab::visible(&idle).len(), 7);
        assert_eq!(ConsoleTab::from_digit('4', &idle), Some(ConsoleTab::Cache));
        assert_eq!(ConsoleTab::from_digit('6', &idle), Some(ConsoleTab::Build));
        assert_eq!(ConsoleTab::from_digit('7', &idle), None);
    }

    fn screen(m: &ConsoleModel, tab: ConsoleTab) -> String {
        let mut term = Terminal::new(TestBackend::new(140, 40)).unwrap();
        term.draw(|f| {
            draw_console(
                f,
                f.area(),
                m,
                tab,
                &super::super::builder::DagBuilder::default(),
                &[],
                &[],
            )
        })
        .unwrap();
        let buf = term.backend().buffer().clone();
        (0..buf.area.height)
            .map(|y| {
                (0..buf.area.width)
                    .map(|x| buf[(x, y)].symbol().to_string())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn privacy_and_clinical_appear_only_with_their_data() {
        let _theme = crate::theme::test_lock();
        theme::detect("always", "unicode");
        // Nothing configured: no Privacy tab, panel or cell, no clinical footer.
        let idle = screen(&ConsoleModel::idle(), ConsoleTab::Home);
        assert!(!idle.contains("Privacy"), "{idle}");
        assert!(!idle.contains("PRIVACY"), "{idle}");
        assert!(!idle.contains("CLINICAL"), "{idle}");
        assert!(idle.contains("(0–6 switch)"), "{idle}");
        // A privacy budget, no restricted corpus: privacy shows, clinical not.
        let mut eps = ConsoleModel::idle();
        eps.corpora.push(CorpusBudget {
            name: "public-eeg".into(),
            eps_spent: 1.0,
            eps_budget: 10.0,
            restricted: false,
        });
        let s = screen(&eps, ConsoleTab::Home);
        assert!(s.contains("4 Privacy"), "{s}");
        assert!(s.contains("PRIVACY"), "{s}");
        assert!(!s.contains("CLINICAL"), "{s}");
        // A restricted corpus: the clinical footer too.
        let demo = screen(&ConsoleModel::demo(), ConsoleTab::Home);
        assert!(demo.contains("CLINICAL HARD-BLOCK"), "{demo}");
        // A Privacy tab asked for without data draws Home.
        let fallback = screen(&ConsoleModel::idle(), ConsoleTab::Privacy);
        assert!(fallback.contains("Plan"), "{fallback}");
        theme::detect("auto", "auto");
    }

    #[test]
    fn ascii_fallback_draws() {
        let _theme = crate::theme::test_lock();
        theme::detect("never", "ascii");
        let m = ConsoleModel::demo();
        let backend = TestBackend::new(100, 36);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| {
            draw_console(
                f,
                f.area(),
                &m,
                ConsoleTab::Home,
                &super::super::builder::DagBuilder::default(),
                &[],
                &[],
            )
        })
        .unwrap();
        theme::detect("auto", "auto");
    }
}
