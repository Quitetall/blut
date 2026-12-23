// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The keymap: one table that both the key handler and the key legend read.
//!
//! [`BINDINGS`] lists every key of the main surfaces (no overlay open) with
//! the contexts it applies in, what it does ([`Action`]) and the words the
//! legend shows. [`lookup`] turns a key press into an [`Action`] by walking
//! the table in order (the first binding that matches wins), and [`legend`]
//! and [`help_lines`] render the same table, skipping a binding whose keys an
//! earlier one already took. So the legend cannot name a key that does
//! something else, or miss one that does something.
//!
//! Not in the table: Ctrl-C (always quits, before anything else), the text
//! editors (recipe picker, args editor, the Build tab's own canvas keys,
//! which draw their own hints) and a recipe's own hotkey on the overview,
//! which comes from the recipe menu (the [`Action::Recipe`] row stands for
//! it in the legend).
//!
//! Esc never quits: it closes an overlay or goes back a level, and on a home
//! surface (console, overview) it does nothing.

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use crate::View;

/// Where a key is pressed: the surface, and for the Experiments view its
/// level. Computed by `App::key_ctx`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Ctx {
    /// The engine console (the home of bare `blut tui`).
    Console,
    /// A cookbook's overview (its home).
    Overview,
    Jobs,
    Log,
    System,
    /// History and Leaderboard.
    Runs,
    Compare,
    /// DAG, Lineage and Metrics: read-only panels.
    Panel,
    Artifacts,
    Catalog,
    Reset,
    Node,
    Queue,
    ExpList,
    ExpBoard,
    ExpDetail,
    /// The GPU handoff view.
    Gpu,
}

impl Ctx {
    /// The detail views: everything that is not a home, the Queue or the
    /// Experiments view.
    const DETAIL: &'static [Ctx] = &[
        Ctx::Jobs,
        Ctx::Log,
        Ctx::System,
        Ctx::Runs,
        Ctx::Compare,
        Ctx::Panel,
        Ctx::Artifacts,
        Ctx::Catalog,
        Ctx::Reset,
        Ctx::Node,
    ];
    const EXP: &'static [Ctx] = &[Ctx::ExpList, Ctx::ExpBoard, Ctx::ExpDetail];
}

/// What a key does.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Action {
    Quit,
    /// Open the key help (every binding of this context).
    Help,
    Refresh,
    Up,
    Down,
    /// Go back a level (never quits).
    Back,
    /// Enter: open the selected row.
    Open,
    /// Cancel the selected job (asks in a modal first).
    Cancel,
    /// The fuzzy recipe picker.
    RecipePicker,
    /// Launch a recipe by its hotkey (keys come from the recipe menu).
    Recipe,
    /// The console's cookbook picker.
    CookbookPicker,
    /// A console tab by its digit.
    Tab,
    /// Switch to a view.
    View(View),
    Queue,
    Experiments,
    /// Mark a run for Compare.
    Mark,
    /// Queue view: pause / unpause the selected job (asks first).
    Pause,
    Unpause,
    /// Queue view: show finished jobs too, or not.
    ToggleAll,
    /// Experiments detail: the next metric; seeds or mean.
    ExpMetric,
    ExpSeeds,
    /// Experiments: the Queue on the selected trial's job.
    ExpQueue,
    /// Experiments: the selected trial's log, DAG or metrics.
    ExpJump(View),
    /// Open the GPU handoff view.
    Gpu,
    /// GPU view: use the GPU at the next checkpoint.
    GpuNext,
    /// GPU view: use the GPU now (asks first).
    GpuNow,
    /// GPU view: give the GPU back to training.
    GpuGive,
    /// GPU view: the next duration (1 hour, 3 hours, until morning).
    GpuFor,
    /// GPU view: back to automatic (drop the override).
    GpuAuto,
}

/// The contexts a binding applies in.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Where {
    All,
    Only(&'static [Ctx]),
}

impl Where {
    fn has(self, ctx: Ctx) -> bool {
        match self {
            Where::All => true,
            Where::Only(list) => list.contains(&ctx),
        }
    }
}

/// One row of the keymap.
#[derive(Debug)]
pub(crate) struct Binding {
    /// The keys (without Ctrl or Alt; Shift is part of the character).
    pub keys: &'static [KeyCode],
    /// How the legend writes the keys.
    pub shown: &'static str,
    /// What the legend says it does.
    pub label: &'static str,
    pub action: Action,
    pub on: Where,
}

const fn b(
    keys: &'static [KeyCode],
    shown: &'static str,
    label: &'static str,
    action: Action,
    on: Where,
) -> Binding {
    Binding {
        keys,
        shown,
        label,
        action,
        on,
    }
}

use KeyCode::{Char as C, Down, Enter, Esc, Up};

const UP: &[KeyCode] = &[Up, C('k')];
const DOWN: &[KeyCode] = &[Down, C('j')];
const BACK: &[KeyCode] = &[Esc, C('b')];
const DIGITS: &[KeyCode] = &[
    C('0'),
    C('1'),
    C('2'),
    C('3'),
    C('4'),
    C('5'),
    C('6'),
    C('7'),
    C('8'),
    C('9'),
];

const QUEUE: Where = Where::Only(&[Ctx::Queue]);
const GPU: Where = Where::Only(&[Ctx::Gpu]);
const EXP: Where = Where::Only(Ctx::EXP);
const DETAIL: Where = Where::Only(Ctx::DETAIL);
const OVERVIEW: Where = Where::Only(&[Ctx::Overview]);
const CONSOLE: Where = Where::Only(&[Ctx::Console]);

/// The keymap, in precedence order: a view's own keys come before the keys
/// every view shares, so the Queue's `x` or the Experiments' `L` win there.
pub(crate) const BINDINGS: &[Binding] = &[
    // ── the Queue view ──────────────────────────────────────────────
    b(UP, "↑↓", "select", Action::Up, QUEUE),
    b(DOWN, "", "", Action::Down, QUEUE),
    b(&[C('p')], "p", "pause", Action::Pause, QUEUE),
    b(&[C('u')], "u", "unpause", Action::Unpause, QUEUE),
    b(&[C('x'), C('c')], "x", "cancel", Action::Cancel, QUEUE),
    b(&[C('a')], "a", "finished too", Action::ToggleAll, QUEUE),
    b(&[C('r')], "r", "refresh", Action::Refresh, QUEUE),
    b(BACK, "b", "back", Action::Back, QUEUE),
    // ── the GPU handoff view ────────────────────────────────────────
    b(
        &[C('n')],
        "n",
        "GPU at next checkpoint",
        Action::GpuNext,
        GPU,
    ),
    b(&[C('t')], "t", "GPU now (asks)", Action::GpuNow, GPU),
    b(&[C('g')], "g", "give GPU back", Action::GpuGive, GPU),
    b(&[C('d')], "d", "how long", Action::GpuFor, GPU),
    b(&[C('a')], "a", "automatic", Action::GpuAuto, GPU),
    b(BACK, "b", "back", Action::Back, GPU),
    // ── the Experiments view ────────────────────────────────────────
    b(UP, "↑↓", "select", Action::Up, EXP),
    b(DOWN, "", "", Action::Down, EXP),
    b(&[Enter], "Enter", "open", Action::Open, EXP),
    b(
        &[C('m')],
        "m",
        "metric",
        Action::ExpMetric,
        Where::Only(&[Ctx::ExpDetail]),
    ),
    b(
        &[C('s')],
        "s",
        "seeds/mean",
        Action::ExpSeeds,
        Where::Only(&[Ctx::ExpDetail]),
    ),
    b(&[C('Q')], "Q", "queue", Action::ExpQueue, EXP),
    b(&[C('L')], "L", "log", Action::ExpJump(View::Log), EXP),
    b(&[C('G')], "G", "DAG", Action::ExpJump(View::Dag), EXP),
    b(
        &[C('M')],
        "M",
        "metrics",
        Action::ExpJump(View::Metrics),
        EXP,
    ),
    b(&[C('r')], "r", "refresh", Action::Refresh, EXP),
    b(BACK, "b", "up", Action::Back, EXP),
    // ── the console ─────────────────────────────────────────────────
    b(DIGITS, "0–9", "tabs", Action::Tab, CONSOLE),
    b(
        &[C('c')],
        "c",
        "cookbook picker",
        Action::CookbookPicker,
        CONSOLE,
    ),
    // ── the overview (a cookbook's home) ────────────────────────────
    b(UP, "↑↓", "select job", Action::Up, OVERVIEW),
    b(DOWN, "", "", Action::Down, OVERVIEW),
    b(&[Enter], "Enter", "log", Action::Open, OVERVIEW),
    b(&[C('x')], "x", "cancel job", Action::Cancel, OVERVIEW),
    b(
        &[C('R')],
        "R",
        "recipe picker",
        Action::RecipePicker,
        OVERVIEW,
    ),
    b(&[], "a–z", "launch recipe", Action::Recipe, OVERVIEW),
    // ── the detail views ────────────────────────────────────────────
    b(BACK, "b", "back", Action::Back, DETAIL),
    b(UP, "↑↓", "move", Action::Up, DETAIL),
    b(DOWN, "", "", Action::Down, DETAIL),
    b(
        &[C('x')],
        "x",
        "cancel job",
        Action::Cancel,
        Where::Only(&[Ctx::Jobs, Ctx::Log]),
    ),
    b(
        &[Enter],
        "Enter",
        "open log",
        Action::Open,
        Where::Only(&[Ctx::Jobs]),
    ),
    b(
        &[Enter],
        "Enter",
        "DAG",
        Action::Open,
        Where::Only(&[Ctx::Runs]),
    ),
    b(
        &[Enter],
        "Enter",
        "run (asks first)",
        Action::Open,
        Where::Only(&[Ctx::Reset]),
    ),
    b(
        &[C('m'), C(' ')],
        "m",
        "mark for compare",
        Action::Mark,
        Where::Only(&[Ctx::Runs]),
    ),
    // ── every surface ───────────────────────────────────────────────
    b(&[C('r')], "r", "refresh", Action::Refresh, Where::All),
    b(&[C('J')], "J", "jobs", Action::View(View::Jobs), Where::All),
    b(&[C('L')], "L", "log", Action::View(View::Log), Where::All),
    b(
        &[C('Y')],
        "Y",
        "system",
        Action::View(View::System),
        Where::All,
    ),
    b(
        &[C('H')],
        "H",
        "history",
        Action::View(View::History),
        Where::All,
    ),
    b(
        &[C('B')],
        "B",
        "leaderboard",
        Action::View(View::Leaderboard),
        Where::All,
    ),
    b(
        &[C('C')],
        "C",
        "compare",
        Action::View(View::Compare),
        Where::All,
    ),
    b(&[C('G')], "G", "DAG", Action::View(View::Dag), Where::All),
    b(
        &[C('I')],
        "I",
        "lineage",
        Action::View(View::Lineage),
        Where::All,
    ),
    b(
        &[C('A')],
        "A",
        "artifacts",
        Action::View(View::Artifacts),
        Where::All,
    ),
    b(
        &[C('M')],
        "M",
        "metrics",
        Action::View(View::Metrics),
        Where::All,
    ),
    b(
        &[C('P')],
        "P",
        "recipe catalog",
        Action::View(View::Catalog),
        Where::All,
    ),
    b(
        &[C('X')],
        "X",
        "maintenance",
        Action::View(View::Reset),
        Where::All,
    ),
    b(&[C('N')], "N", "node", Action::View(View::Node), Where::All),
    b(&[C('Q')], "Q", "queue", Action::Queue, Where::All),
    b(
        &[C('E')],
        "E",
        "experiments",
        Action::Experiments,
        Where::All,
    ),
    b(&[C('U')], "U", "GPU handoff", Action::Gpu, Where::All),
    b(&[C('?')], "?", "keys", Action::Help, Where::All),
    b(&[C('q')], "q", "quit", Action::Quit, Where::All),
];

/// The action of `k` in `ctx`, if the keymap binds it. A key with Ctrl or
/// Alt held is never in the table.
pub(crate) fn lookup(ctx: Ctx, k: &KeyEvent) -> Option<Action> {
    if k.modifiers
        .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT)
    {
        return None;
    }
    BINDINGS
        .iter()
        .find(|bd| bd.on.has(ctx) && bd.keys.contains(&k.code))
        .map(|bd| bd.action)
}

/// The bindings in force in `ctx`, in table order, minus those whose keys an
/// earlier binding already took (they can never fire there).
pub(crate) fn in_force(ctx: Ctx) -> Vec<&'static Binding> {
    let mut taken: Vec<KeyCode> = Vec::new();
    let mut out = Vec::new();
    for bd in BINDINGS.iter().filter(|bd| bd.on.has(ctx)) {
        let live: Vec<KeyCode> = bd
            .keys
            .iter()
            .copied()
            .filter(|k| !taken.contains(k))
            .collect();
        if live.is_empty() && !bd.keys.is_empty() {
            continue;
        }
        taken.extend(live);
        out.push(bd);
    }
    out
}

/// How the legend writes a binding's keys; the console's tab digits name
/// only the tabs there are.
fn shown(bd: &Binding, tabs: usize) -> String {
    match bd.action {
        Action::Tab => format!("0–{}", tabs.saturating_sub(1)),
        _ => bd.shown.to_string(),
    }
}

/// The one-line key legend of `ctx`: every binding in force with a label,
/// the view switches folded into one `J/L/…` entry. `tabs` is the number of
/// console tabs shown.
pub(crate) fn legend(ctx: Ctx, tabs: usize) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut views: Vec<&str> = Vec::new();
    let mut views_at = None;
    for bd in in_force(ctx) {
        if bd.label.is_empty() {
            continue;
        }
        if let Action::View(_) = bd.action {
            views_at.get_or_insert(parts.len());
            views.push(bd.shown);
            continue;
        }
        parts.push(format!("{} {}", shown(bd, tabs), bd.label));
    }
    if let Some(at) = views_at {
        parts.insert(at, format!("{} views", views.join("/")));
    }
    parts.join(" • ")
}

/// Every binding in force in `ctx`, one `(keys, what)` row each, for the
/// `?` help.
pub(crate) fn help_lines(ctx: Ctx, tabs: usize) -> Vec<(String, String)> {
    let mut rows: Vec<(String, String)> = Vec::new();
    for bd in in_force(ctx) {
        if bd.label.is_empty() {
            // The second half of a pair (↓ after ↑): fold into the row above.
            continue;
        }
        let mut keys = shown(bd, tabs);
        if bd.keys.contains(&Esc) {
            keys = format!("Esc/{keys}");
        }
        rows.push((keys, bd.label.to_string()));
    }
    rows.push(("Ctrl-C".into(), "quit".into()));
    rows
}

/// How the legend writes the key of `action` in `ctx`, if one is bound
/// there: for views that name their keys in their own text.
pub(crate) fn key_of(ctx: Ctx, action: Action) -> Option<&'static str> {
    in_force(ctx)
        .into_iter()
        .find(|bd| bd.action == action && !bd.label.is_empty())
        .map(|bd| bd.shown)
}

/// Every character the overview binds, which no recipe hotkey may take.
pub(crate) fn overview_chars() -> Vec<char> {
    in_force(Ctx::Overview)
        .iter()
        .flat_map(|bd| bd.keys.iter())
        .filter_map(|k| match k {
            KeyCode::Char(c) => Some(*c),
            _ => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: &[Ctx] = &[
        Ctx::Console,
        Ctx::Overview,
        Ctx::Jobs,
        Ctx::Log,
        Ctx::System,
        Ctx::Runs,
        Ctx::Compare,
        Ctx::Panel,
        Ctx::Artifacts,
        Ctx::Catalog,
        Ctx::Reset,
        Ctx::Node,
        Ctx::Queue,
        Ctx::ExpList,
        Ctx::ExpBoard,
        Ctx::ExpDetail,
        Ctx::Gpu,
    ];

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    #[test]
    fn esc_never_quits_anywhere() {
        for &ctx in ALL {
            assert_ne!(lookup(ctx, &key(Esc)), Some(Action::Quit), "{ctx:?}");
        }
        // On a home surface Esc does nothing at all.
        assert_eq!(lookup(Ctx::Console, &key(Esc)), None);
        assert_eq!(lookup(Ctx::Overview, &key(Esc)), None);
    }

    #[test]
    fn every_legend_entry_is_what_its_key_does() {
        // For each context, each binding the legend shows is the one lookup
        // returns for each of its keys: the legend cannot lie.
        for &ctx in ALL {
            for bd in in_force(ctx) {
                for k in bd.keys {
                    let got = lookup(ctx, &key(*k));
                    if got != Some(bd.action) {
                        // Only a key an earlier binding took may differ, and
                        // in_force drops such a key from the legend.
                        let earlier = BINDINGS
                            .iter()
                            .take_while(|x| !std::ptr::eq(*x, bd))
                            .any(|x| x.on.has(ctx) && x.keys.contains(k));
                        assert!(earlier, "{ctx:?}: {k:?} shows {:?}", bd.action);
                    }
                }
            }
        }
    }

    #[test]
    fn the_legend_names_cancel_on_x_and_the_cookbook_picker_on_c() {
        let console = legend(Ctx::Console, 8);
        assert!(console.contains("c cookbook picker"), "{console}");
        assert!(console.contains("0–7 tabs"), "{console}");
        assert!(
            !console.contains("x cancel"),
            "x does nothing on the console"
        );
        for ctx in [Ctx::Overview, Ctx::Jobs, Ctx::Log, Ctx::Queue] {
            let l = legend(ctx, 8);
            assert!(l.contains("x cancel"), "{ctx:?}: {l}");
            assert_eq!(lookup(ctx, &key(C('x'))), Some(Action::Cancel));
        }
        // On Jobs `c` is no cancel (it is no key at all there).
        assert_eq!(lookup(Ctx::Jobs, &key(C('c'))), None);
    }

    #[test]
    fn the_view_switches_fold_into_one_entry() {
        let l = legend(Ctx::Console, 7);
        assert!(l.contains("J/L/Y/H/B/C/G/I/A/M/P/X/N views"), "{l}");
        assert!(l.contains("0–6 tabs"), "{l}");
    }

    #[test]
    fn a_shadowed_key_is_not_in_the_legend() {
        // In the Experiments board `L` is the trial's log, not the Log view.
        let l = legend(Ctx::ExpBoard, 8);
        assert!(l.contains("L log"), "{l}");
        assert!(!l.contains("J/L/"), "the global L is shadowed: {l}");
        assert_eq!(
            lookup(Ctx::ExpBoard, &key(C('L'))),
            Some(Action::ExpJump(View::Log))
        );
    }

    #[test]
    fn ctrl_keys_are_not_in_the_table() {
        let k = KeyEvent::new(C('q'), KeyModifiers::CONTROL);
        assert_eq!(lookup(Ctx::Console, &k), None);
    }

    #[test]
    fn help_lists_every_binding_with_a_label() {
        let rows = help_lines(Ctx::Jobs, 8);
        assert!(rows.iter().any(|(k, w)| k == "Esc/b" && w == "back"));
        assert!(rows.iter().any(|(k, w)| k == "x" && w == "cancel job"));
        assert!(rows.iter().any(|(k, w)| k == "N" && w == "node"));
        assert!(rows.iter().any(|(k, _)| k == "Ctrl-C"));
    }
}
