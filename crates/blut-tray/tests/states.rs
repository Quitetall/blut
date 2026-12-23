// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Every state the contract fixtures describe, read, mapped to an icon and
//! drawn as the tray's view (icon, tooltip, menu), against golden text.

mod common;

use blut_tray::status::{GpuState, JobState, Loss, Release, Status};
use blut_tray::view::Icon;
use common::*;

fn status(name: &str) -> Status {
    Status::parse(&fixture(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

#[test]
fn each_fixture_maps_to_its_state_icon_and_summary() {
    let utc = jiff::tz::TimeZone::UTC;
    let cases = [
        (
            "training",
            GpuState::Training,
            Icon::Training,
            "GPU: training (next checkpoint ~6 min)",
        ),
        (
            "draining",
            GpuState::Draining,
            Icon::Draining,
            "GPU: draining (yours at the checkpoint, ~4 min)",
        ),
        (
            "stopping",
            GpuState::Draining,
            Icon::Draining,
            "GPU: training is stopping",
        ),
        (
            "yours",
            GpuState::Yours,
            Icon::Yours,
            "GPU: yours until 23:00, 1 job waiting",
        ),
        (
            "resuming",
            GpuState::Training,
            Icon::Training,
            "GPU: training",
        ),
        ("idle", GpuState::Away, Icon::Away, "GPU: free for training"),
        (
            "unknown",
            GpuState::Away,
            Icon::Away,
            "GPU: free (presence unknown)",
        ),
        ("off", GpuState::Off, Icon::Off, "GPU: presence is off"),
        ("no_gpu_jobs", GpuState::Yours, Icon::Yours, "GPU: yours"),
        (
            "two_jobs",
            GpuState::Training,
            Icon::Training,
            "GPU: training (next checkpoint ~6 min)",
        ),
        (
            "real_draining",
            GpuState::Draining,
            Icon::Draining,
            "GPU: draining (yours at the checkpoint, <1 min)",
        ),
    ];
    for (name, state, icon, summary) in cases {
        let s = status(name);
        assert_eq!(s.gpu_state(), state, "{name}");
        assert_eq!(s.summary(&utc), summary, "{name}");
        let (mut c, rec) = controller(FakeCli::new(Ok(fixture(name))));
        c.poll();
        assert_eq!(rec.last().icon, icon, "{name}");
        assert_eq!(rec.last().title, summary, "{name}");
    }
}

#[test]
fn every_fixture_view_matches_its_golden() {
    for name in FIXTURES {
        let (mut c, rec) = controller(FakeCli::new(Ok(fixture(name))));
        c.poll();
        golden(name, &rec.last().render());
    }
}

#[test]
fn a_failed_read_shows_the_error_icon_and_keeps_the_actions() {
    let (mut c, rec) = controller(FakeCli::new(Err("`blut host presence show` failed".into())));
    c.poll();
    let view = rec.last();
    assert_eq!(view.icon, Icon::Error);
    assert_eq!(view.title, "GPU: cannot read presence");
    assert_eq!(
        view.details,
        vec!["`blut host presence show` failed".to_string()]
    );
    golden("error", &view.render());
    // The set may work where the show failed.
    let take = view
        .commands()
        .into_iter()
        .filter(|(path, _, _)| path[0].starts_with("Use GPU"))
        .all(|(_, _, enabled)| enabled);
    assert!(take, "{}", view.render());
}

#[test]
fn loss_and_next_checkpoint_follow_the_jobs() {
    assert_eq!(status("training").loss_if_now(), Loss::About(720));
    assert_eq!(status("training").next_checkpoint_secs(), Some(360));
    // A job without a checkpoint record: the loss is unknown, and so is when
    // the GPU would be free (the drain-less job stops gracefully, the other
    // drains in 6 minutes).
    assert_eq!(status("two_jobs").loss_if_now(), Loss::Unknown);
    assert_eq!(status("two_jobs").next_checkpoint_secs(), Some(360));
    // Nothing holds the GPU: nothing is lost.
    assert_eq!(status("yours").loss_if_now(), Loss::Nothing);
    assert_eq!(status("idle").loss_if_now(), Loss::Nothing);
    assert_eq!(status("yours").next_checkpoint_secs(), None);
    // The stopping job has no checkpoint on record.
    assert_eq!(status("stopping").loss_if_now(), Loss::Unknown);
}

#[test]
fn the_menu_labels_carry_the_estimates() {
    let (mut c, rec) = controller(FakeCli::new(Ok(fixture("training"))));
    c.poll();
    let labels: Vec<String> = rec
        .last()
        .commands()
        .into_iter()
        .map(|(path, _, _)| path[0].clone())
        .collect();
    assert!(
        labels.contains(&"Use GPU at next checkpoint (~6 min)".to_string()),
        "{labels:?}"
    );
    assert!(
        labels.contains(&"Use GPU now (lose ~12 min)".to_string()),
        "{labels:?}"
    );
    assert!(labels.contains(&"Give GPU back".to_string()), "{labels:?}");
    assert!(labels.contains(&"Open BLUT".to_string()), "{labels:?}");
}

#[test]
fn back_to_automatic_is_offered_only_under_an_override() {
    for (name, offered) in [
        ("draining", true),
        ("real_draining", true),
        ("yours", true),
        ("training", false),
        ("idle", false),
    ] {
        let (mut c, rec) = controller(FakeCli::new(Ok(fixture(name))));
        c.poll();
        let auto = rec
            .last()
            .commands()
            .into_iter()
            .find(|(path, _, _)| path == &["Back to automatic"])
            .expect("the entry is always there");
        assert_eq!(auto.2, offered, "{name}");
    }
}

/// `real_draining.json` is what the engine printed (tests/gpu_release.rs,
/// a fake GPU) while a job drained, its `by` made anonymous: every key the
/// tray reads, read as the engine meant it.
#[test]
fn the_engine_output_reads_as_the_engine_meant_it() {
    let s = status("real_draining");
    assert!(s.configured && s.has_override());
    assert_eq!(s.profile, "present");
    let jobs = s.gpu_jobs.as_ref().expect("gpu_jobs");
    assert_eq!(jobs.len(), 1);
    let j = &jobs[0];
    assert_eq!(j.job, "20261223-184430-237185627");
    assert_eq!((j.node.as_str(), j.gpus.as_str()), ("0", "1 GPU"));
    assert_eq!(j.state, JobState::Draining);
    assert_eq!(j.release, Some(Release::NextCheckpoint));
    assert!(j.preemptible && j.drain);
    assert_eq!(
        (j.lose_if_now_secs, j.next_checkpoint_in_secs),
        (Some(1), Some(1))
    );
    assert_eq!(j.last_checkpoint_step, None);
    assert_eq!(s.override_until_unix_ms, Some(1_798_052_070_663));
}

#[test]
fn presence_off_greys_out_every_action() {
    let (mut c, rec) = controller(FakeCli::new(Ok(fixture("off"))));
    c.poll();
    for (path, _, enabled) in rec.last().commands() {
        let action = !matches!(path[0].as_str(), "Open BLUT" | "Refresh" | "Quit tray");
        assert_eq!(enabled, !action, "{path:?}");
    }
}
