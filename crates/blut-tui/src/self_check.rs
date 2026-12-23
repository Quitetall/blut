// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut tui --check`: every view and overlay drawn headless.

use super::*;

/// `blut tui --check` (P12 / F6): a REAL self-check in the shipped binary, not a
/// unit-test-only affordance. Builds the App from the live registry and renders
/// every view headless to a `TestBackend`, asserting each produces a non-blank
/// buffer; exits 0 on success. Lets CI / an operator verify the cockpit builds
/// + every view draws without entering raw mode.
pub fn check(registry: impl Into<std::sync::Arc<blut::framework::Catalog>>) -> Result<()> {
    use ratatui::backend::TestBackend;
    let views = [
        View::Console,
        View::Cockpit,
        View::Jobs,
        View::Log,
        View::System,
        View::History,
        View::Leaderboard,
        View::Compare,
        View::Dag,
        View::Lineage,
        View::Artifacts,
        View::Metrics,
        View::Catalog,
        View::Reset,
        View::Queue,
        View::Experiments,
        View::Node,
        View::Gpu,
    ];
    let mut app = App::new(registry);
    app.refresh_jobs();
    let mut term = Terminal::new(TestBackend::new(120, 40)).context("test terminal")?;
    for view in views {
        app.view = view;
        term.draw(|f| draw(f, &mut app))
            .with_context(|| format!("draw view {view:?}"))?;
        let blank = term
            .backend()
            .buffer()
            .content()
            .iter()
            .all(|c| c.symbol().trim().is_empty());
        if blank {
            anyhow::bail!("tui --check: view {view:?} rendered a completely blank buffer");
        }
    }

    // Render every console drill-down tab (Home/Plan/…/Build) so the Build tab's
    // ingredient palette + canvas paint against the LIVE registry, not just the
    // empty-palette unit fixture.
    app.view = View::Console;
    let mut tabs_checked = 0usize;
    for d in ['0', '1', '2', '3', '4', '5', '6', '7'] {
        if let Some(tab) = console::ConsoleTab::from_digit(d, &app.console) {
            app.console_tab = tab;
            term.draw(|f| draw(f, &mut app))
                .with_context(|| format!("draw console tab {tab:?}"))?;
            tabs_checked += 1;
        }
    }
    app.console_tab = console::ConsoleTab::Home;

    // Also render every modal OVERLAY headless so a future break in the recipe
    // Picker, the F2 per-field args form (+ its raw-JSON fallback), or the F3
    // dataset picker is caught by `tui --check`, not just by unit tests.
    app.view = View::Cockpit;
    let mut overlays_checked = 0usize;
    // Recipe picker.
    app.open_picker();
    overlays_checked += render_overlay_check(&mut term, &mut app, "Picker")?;
    // The per-field form + raw fallback + dataset picker need a recipe; only
    // exercise them when the live catalog has one (blut-core's bare registry
    // may be empty — then the overlay paths are covered by the unit fixtures).
    if let Some(recipe) = app.catalog.first().copied() {
        app.open_editor(recipe);
        overlays_checked += render_overlay_check(&mut term, &mut app, "Editor(form)")?;
        // Flip to the raw-JSON fallback and render that surface too.
        if let Overlay::Editor {
            raw_mode,
            raw_buffer,
            fields,
            ..
        } = &mut app.overlay
        {
            *raw_buffer = assemble_fields(fields);
            *raw_mode = true;
        }
        overlays_checked += render_overlay_check(&mut term, &mut app, "Editor(raw)")?;
        // Dataset picker with a synthetic row (no DB touch) so the draw path
        // is exercised even on a box with no registered datasets.
        app.overlay = Overlay::DatasetPicker {
            recipe,
            datasets: vec![DatasetChoice {
                name: "example".into(),
                kind: recipe
                    .input_kinds
                    .first()
                    .copied()
                    .unwrap_or("dataset")
                    .into(),
                source_path: "/path/to/example.jsonl".into(),
                n_examples: 1,
            }],
            cursor: 0,
        };
        overlays_checked += render_overlay_check(&mut term, &mut app, "DatasetPicker")?;
    }
    // The key help.
    app.overlay = Overlay::Help {
        ctx: keymap::Ctx::Overview,
    };
    overlays_checked += render_overlay_check(&mut term, &mut app, "Help")?;
    app.overlay = Overlay::None;
    // The job-cancel and Maintenance confirm modals.
    app.cancel_confirm = Some("20261221-000000-000000000".into());
    overlays_checked += render_overlay_check(&mut term, &mut app, "Cancel(confirm)")?;
    app.cancel_confirm = None;
    app.view = View::Reset;
    app.reset_confirm = RESET_ROWS.first().copied();
    overlays_checked += render_overlay_check(&mut term, &mut app, "Reset(confirm)")?;
    app.reset_confirm = None;
    // The Queue view with rows and its y/N confirm, from a built-in sample:
    // the check never reads this host's queue.
    app.view = View::Queue;
    app.queue = queue_view::QueueView::sample();
    overlays_checked += render_overlay_check(&mut term, &mut app, "Queue(confirm)")?;
    app.queue = queue_view::QueueView::new();
    // Every level of the Experiments view, from its built-in sample: the check
    // never reads this host's experiment ledger.
    app.view = View::Experiments;
    app.exp = exp_view::ExpView::sample()
        .map_err(|e| anyhow::anyhow!("tui --check: the Experiments sample: {e}"))?;
    for level in exp_view::Level::ALL {
        app.exp.level = level;
        overlays_checked +=
            render_overlay_check(&mut term, &mut app, &format!("Experiments({level:?})"))?;
    }
    app.exp = exp_view::ExpView::new();
    // The GPU handoff with a training job and the "use the GPU now" confirm,
    // from a built-in sample: the check never runs the CLI.
    app.view = View::Gpu;
    app.gpu = gpu_view::GpuView::sample();
    overlays_checked += render_overlay_check(&mut term, &mut app, "Gpu(confirm)")?;
    app.gpu.confirm = None;
    overlays_checked += render_overlay_check(&mut term, &mut app, "Gpu")?;
    app.gpu = gpu_view::GpuView::new();

    println!(
        "blut tui --check: OK ({} views + {tabs_checked} console tabs + {overlays_checked} overlays render)",
        views.len()
    );
    Ok(())
}

/// Render the current frame (whatever overlay is set on `app`) to the test
/// backend and assert it isn't completely blank. Returns 1 so callers can sum
/// a count. Helper for [`check`] so the overlay smoke-checks stay DRY.
fn render_overlay_check(
    term: &mut Terminal<ratatui::backend::TestBackend>,
    app: &mut App,
    label: &str,
) -> Result<usize> {
    term.draw(|f| draw(f, app))
        .with_context(|| format!("draw overlay {label}"))?;
    let blank = term
        .backend()
        .buffer()
        .content()
        .iter()
        .all(|c| c.symbol().trim().is_empty());
    if blank {
        anyhow::bail!("tui --check: overlay {label} rendered a completely blank buffer");
    }
    Ok(1)
}
