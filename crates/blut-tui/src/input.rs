// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Key handling: overlays first, then the keymap's actions.

use super::*;

pub(super) fn handle_key(app: &mut App, k: event::KeyEvent) {
    // Ctrl-C always quits, regardless of overlay state.
    if k.modifiers.contains(KeyModifiers::CONTROL) && matches!(k.code, KeyCode::Char('c')) {
        app.quit = true;
        return;
    }
    match &mut app.overlay {
        // Any key closes the key help.
        Overlay::Help { .. } => app.overlay = Overlay::None,
        Overlay::CookbookPicker { cursor, items } => match k.code {
            // Esc stays in BLUT (the console is the whole surface).
            KeyCode::Esc => app.overlay = Overlay::None,
            KeyCode::Up | KeyCode::Char('k') => *cursor = cursor.saturating_sub(1),
            KeyCode::Down | KeyCode::Char('j') => {
                let last = items.len().saturating_sub(1);
                *cursor = (*cursor + 1).min(last);
            }
            KeyCode::Enter => {
                // Copy the index out so the `app.overlay` borrow ends before we
                // mutate `app`; quitting the loop makes run_app return
                // OpenCookbookTui(idx) and the CLI launches that cookbook's TUI.
                let idx = *cursor;
                app.overlay = Overlay::None;
                app.launch_cookbook = Some(idx);
                app.quit = true;
            }
            _ => {}
        },
        Overlay::Editor {
            fields,
            focus,
            raw_mode,
            raw_buffer,
            ..
        } => {
            // Ctrl+R toggles the raw-JSON fallback (F2 keeps a raw escape
            // hatch, but the per-field form is the default). Handled in a
            // method so a parse failure on raw→form can set a status message
            // (needs &mut self, not just the overlay borrow).
            if matches!(k.code, KeyCode::Char('r')) && k.modifiers.contains(KeyModifiers::CONTROL) {
                app.toggle_editor_raw_mode();
                return;
            }
            if *raw_mode {
                // Freeform JSON buffer (the fallback). Same keys as the old
                // single-buffer editor: type / Backspace edit, Enter inserts a
                // newline, Ctrl/Shift+Enter submits, Esc cancels.
                match k.code {
                    KeyCode::Esc => app.overlay = Overlay::None,
                    KeyCode::Enter
                        if k.modifiers.contains(KeyModifiers::CONTROL)
                            || k.modifiers.contains(KeyModifiers::SHIFT) =>
                    {
                        app.submit_editor();
                    }
                    KeyCode::Enter | KeyCode::Char('\n') => raw_buffer.push('\n'),
                    KeyCode::Backspace => {
                        raw_buffer.pop();
                    }
                    KeyCode::Char(c) => raw_buffer.push(c),
                    _ => {}
                }
            } else {
                // Per-field form (DEFAULT). ↑↓/Tab move between rows; typing
                // edits the focused row's value; Backspace deletes a char;
                // Ctrl/Shift+Enter (or plain Enter) submits.
                let n = fields.len();
                match k.code {
                    KeyCode::Esc => app.overlay = Overlay::None,
                    KeyCode::Up => {
                        if n > 0 {
                            *focus = (*focus + n - 1) % n;
                        }
                    }
                    KeyCode::Down | KeyCode::Tab => {
                        if n > 0 {
                            *focus = (*focus + 1) % n;
                        }
                    }
                    KeyCode::BackTab => {
                        if n > 0 {
                            *focus = (*focus + n - 1) % n;
                        }
                    }
                    KeyCode::Enter => app.submit_editor(),
                    KeyCode::Backspace => {
                        if let Some(f) = fields.get_mut(*focus) {
                            f.value.pop();
                        }
                    }
                    KeyCode::Char(c) => {
                        if let Some(f) = fields.get_mut(*focus) {
                            f.value.push(c);
                        }
                    }
                    _ => {}
                }
            }
        }
        Overlay::DatasetPicker {
            recipe,
            datasets,
            cursor,
        } => match k.code {
            // Esc SKIPS the picker → open the editor with no dataset injected
            // (recipe input typed by hand). Matches the "Esc to skip" contract.
            KeyCode::Esc => {
                let recipe = *recipe;
                app.open_editor(recipe);
            }
            KeyCode::Up | KeyCode::Char('k') => *cursor = cursor.saturating_sub(1),
            KeyCode::Down | KeyCode::Char('j') => {
                let last = datasets.len().saturating_sub(1);
                *cursor = (*cursor + 1).min(last);
            }
            KeyCode::Enter => {
                let recipe = *recipe;
                if let Some(choice) = datasets.get(*cursor).cloned() {
                    app.pick_dataset(recipe, &choice);
                }
            }
            _ => {}
        },
        Overlay::Picker { query, cursor } => match k.code {
            KeyCode::Esc => app.overlay = Overlay::None,
            KeyCode::Up | KeyCode::Char('k') if k.modifiers.contains(KeyModifiers::CONTROL) => {
                *cursor = cursor.saturating_sub(1)
            }
            KeyCode::Down | KeyCode::Char('j') if k.modifiers.contains(KeyModifiers::CONTROL) => {
                // TUI-07: clamp to the last filtered row so Down-past-end
                // stays in range (and Enter never no-ops on a phantom row).
                let last = App::filter_recipes(&app.catalog, query)
                    .len()
                    .saturating_sub(1);
                *cursor = (*cursor + 1).min(last);
            }
            KeyCode::Up => *cursor = cursor.saturating_sub(1),
            KeyCode::Down => {
                // TUI-07: clamp to the last filtered row.
                let last = App::filter_recipes(&app.catalog, query)
                    .len()
                    .saturating_sub(1);
                *cursor = (*cursor + 1).min(last);
            }
            KeyCode::Backspace => {
                query.pop();
                *cursor = 0;
            }
            KeyCode::Char(c) => {
                query.push(c);
                *cursor = 0;
            }
            KeyCode::Enter => {
                let filtered = App::filter_recipes(&app.catalog, query);
                if let Some(idx) = filtered.get(*cursor) {
                    let recipe = app.catalog[*idx];
                    // F3/U5: route through the kind-filtered dataset picker
                    // (which itself skips straight to the editor when the
                    // recipe has no input_kinds).
                    app.open_dataset_picker(recipe);
                }
            }
            _ => {}
        },
        Overlay::None => handle_key_main(app, k),
    }
}

/// Key handling for the non-overlay (main) state. An open confirm modal takes
/// every key first; the Build tab's canvas takes its own; everything else goes
/// through the keymap ([`keymap::lookup`]), the same table the legend shows.
fn handle_key_main(app: &mut App, k: event::KeyEvent) {
    // An open confirm takes every key: `y` does it, anything else leaves it.
    if let Some(job) = app.cancel_confirm.take() {
        if matches!(k.code, KeyCode::Char('y' | 'Y')) {
            app.start_cancel(job);
        } else {
            app.set_status(format!("did not cancel job {job}"));
        }
        return;
    }
    if let Some(action) = app.reset_confirm.take() {
        if matches!(k.code, KeyCode::Char('y' | 'Y')) {
            app.run_reset(action);
        } else {
            app.set_status(format!("did not run: {}", action.label()));
        }
        return;
    }
    if app.view == View::Queue && queue_view::answer_confirm(app, k) {
        return;
    }
    if app.view == View::Gpu && gpu_view::answer_confirm(app, k) {
        return;
    }
    // On the Build tab, the DAG builder consumes its own keys first (add /
    // wire / delete / validate / write); anything it ignores falls through
    // to the keymap.
    if !app.cookbook_mode
        && app.view == View::Console
        && app.console_tab == console::ConsoleTab::Build
        && app
            .builder
            .handle_key(k.code, &app.ingredients, &app.registry)
    {
        return;
    }
    let ctx = app.key_ctx();
    match keymap::lookup(ctx, &k) {
        Some(action) => perform(app, ctx, action, k),
        None if ctx == keymap::Ctx::Overview => launch_recipe_hotkey(app, k),
        None => {}
    }
}

/// A recipe's own hotkey on the overview: open its dataset picker (which goes
/// straight to the args editor when the recipe takes no input).
fn launch_recipe_hotkey(app: &mut App, k: event::KeyEvent) {
    let KeyCode::Char(c) = k.code else {
        return;
    };
    let menu = App::recipe_menu(&app.catalog);
    if let Some((_, recipe)) = menu.iter().find(|(key, _)| *key == Some(c)) {
        app.open_dataset_picker(recipe);
    }
}

/// Do what the keymap says `action` does in `ctx`.
fn perform(app: &mut App, ctx: keymap::Ctx, action: keymap::Action, k: event::KeyEvent) {
    use keymap::{Action as A, Ctx};
    let exp = matches!(ctx, Ctx::ExpList | Ctx::ExpBoard | Ctx::ExpDetail);
    match action {
        A::Quit => app.quit = true,
        A::Help => app.overlay = Overlay::Help { ctx },
        A::Refresh if ctx == Ctx::Queue => {
            app.queue.reload();
            app.set_status("refreshed");
        }
        A::Refresh if ctx == Ctx::Gpu => {
            app.gpu.force = true;
            app.gpu.tick(true);
            app.set_status("reading the GPU status");
        }
        A::Refresh if exp => {
            app.exp.refresh(true);
            app.set_status("refreshed");
        }
        A::Refresh => {
            app.refresh_all();
            app.set_status("refreshed");
        }
        A::Up | A::Down => {
            let d = if action == A::Up { -1 } else { 1 };
            match ctx {
                Ctx::Queue => app.queue.move_cursor(d),
                _ if exp => app.exp.move_cursor(d),
                Ctx::Overview | Ctx::Jobs | Ctx::Log => app.move_selection(d),
                _ => app.move_list(d),
            }
        }
        A::Back => {
            if ctx == Ctx::Queue {
                let back = app.queue.back;
                app.set_view(back);
            } else if ctx == Ctx::Gpu {
                let back = app.gpu.back;
                app.set_view(back);
            } else if exp {
                exp_view::up(app);
            } else if !exp_view::back_from_jump(app) {
                app.set_view(app.home_view());
            }
        }
        A::Open => match ctx {
            _ if exp => app.exp.enter(),
            Ctx::Overview | Ctx::Jobs => {
                app.refresh_log();
                app.set_view(View::Log);
            }
            // Drill from a run into its plan DAG.
            Ctx::Runs => app.set_view(View::Dag),
            Ctx::Reset => app.fire_reset(),
            _ => {}
        },
        A::Cancel if ctx == Ctx::Queue => queue_view::ask(app, queue_view::ActionKind::Cancel),
        A::Cancel => app.cancel_selected(),
        A::Pause => queue_view::ask(app, queue_view::ActionKind::Pause),
        A::Unpause => queue_view::ask(app, queue_view::ActionKind::Unpause),
        A::ToggleAll => {
            app.queue.all = !app.queue.all;
            app.queue.reload();
            app.set_status(if app.queue.all {
                "showing finished jobs too"
            } else {
                "showing live jobs only"
            });
        }
        A::RecipePicker => app.open_picker(),
        A::Recipe => launch_recipe_hotkey(app, k),
        A::CookbookPicker => app.open_cookbook_picker(),
        A::Tab => {
            if let KeyCode::Char(c) = k.code
                && let Some(t) = console::ConsoleTab::from_digit(c, &app.console)
            {
                app.console_tab = t;
            }
        }
        A::View(view) => app.set_view(view),
        A::Queue => app.open_queue(),
        A::Experiments => exp_view::open(app),
        A::Mark => app.toggle_mark(),
        A::ExpMetric => {
            let line = app.exp.next_metric();
            app.set_status(line);
        }
        A::ExpSeeds => exp_view::toggle_seeds(app),
        A::ExpQueue => exp_view::open_queue(app),
        A::ExpJump(view) => exp_view::jump(app, view),
        A::Gpu => gpu_view::open(app),
        A::GpuNext => {
            let for_ = app.gpu.for_;
            let release = gpu::Release::NextCheckpoint;
            gpu_view::act(app, gpu::Action::Take { release, for_ });
        }
        A::GpuNow => gpu_view::ask_now(app),
        A::GpuGive => {
            let for_ = app.gpu.for_;
            gpu_view::act(app, gpu::Action::GiveBack { for_ });
        }
        A::GpuFor => gpu_view::next_for(app),
        A::GpuAuto => gpu_view::act(app, gpu::Action::Automatic),
    }
}
