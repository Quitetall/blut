// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Tests of the outside-job records: phases merged in any order, many
//! writers at once, dead wrappers and old ended jobs dropped and pruned,
//! bounds, and the session a job came from.

use super::*;

const NOW: u64 = 1_798_059_600_000;

fn me() -> u32 {
    std::process::id()
}

fn note(id: &str) -> Note {
    Note {
        id: id.into(),
        pool: "oneoff".into(),
        pid: me(),
        command: vec!["cargo".into(), "test".into(), "-p".into(), "blut".into()],
        cwd: Some(PathBuf::from("/mnt/4tb/tmp/blut-worktrees/outside-jobs")),
        ..Note::default()
    }
}

/// A pid that is not running: a child that has exited and been reaped.
fn dead_pid() -> u32 {
    let mut child = std::process::Command::new("true").spawn().unwrap();
    let pid = child.id();
    child.wait().unwrap();
    pid
}

#[test]
fn a_job_goes_from_waiting_to_running_to_ended() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    note_at(d, Phase::Wait, &note("j1"), NOW).unwrap();
    let jobs = list_at(d, NOW + 5_000).unwrap();
    assert_eq!(jobs.len(), 1);
    let j = &jobs[0];
    assert_eq!(j.state, OutsideState::Waiting);
    assert_eq!(j.pool, "oneoff");
    assert_eq!(j.command.as_deref(), Some("cargo test -p blut"));
    assert_eq!(j.session.as_deref(), Some("blut/outside-jobs"));
    assert_eq!(j.waited_ms(NOW + 5_000), Some(5_000));
    assert_eq!(j.ran_ms(NOW + 5_000), None);

    let run = Note {
        slot: Some("oneoff-slot1".into()),
        ..note("j1")
    };
    note_at(d, Phase::Run, &run, NOW + 7_000).unwrap();
    let j = list_at(d, NOW + 9_000).unwrap().remove(0);
    assert_eq!(j.state, OutsideState::Running);
    assert_eq!(j.slot.as_deref(), Some("oneoff-slot1"));
    assert_eq!(j.waited_ms(NOW + 9_000), Some(7_000));
    assert_eq!(j.ran_ms(NOW + 9_000), Some(2_000));

    let end = Note {
        exit_code: Some(101),
        ..note("j1")
    };
    note_at(d, Phase::End, &end, NOW + 10_000).unwrap();
    let j = list_at(d, NOW + 11_000).unwrap().remove(0);
    assert_eq!(j.state, OutsideState::Ended);
    assert_eq!(j.exit_code, Some(101));
    assert_eq!(j.ran_ms(NOW + 60_000), Some(3_000));
    // Only the wait phase carries the command: a later phase cannot change it.
    assert_eq!(j.command.as_deref(), Some("cargo test -p blut"));
}

#[test]
fn phases_that_land_out_of_order_merge_the_same() {
    // The wrapper sends each phase in the background, so `run` may land
    // before `wait`.
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    note_at(d, Phase::Run, &note("j2"), NOW + 3_000).unwrap();
    let j = list_at(d, NOW + 4_000).unwrap().remove(0);
    assert_eq!(j.state, OutsideState::Running);
    assert_eq!(j.command, None);
    note_at(d, Phase::Wait, &note("j2"), NOW).unwrap();
    let j = list_at(d, NOW + 4_000).unwrap().remove(0);
    assert_eq!(j.state, OutsideState::Running);
    assert_eq!(j.waited_ms(NOW + 4_000), Some(3_000));
    assert_eq!(j.command.as_deref(), Some("cargo test -p blut"));
}

#[test]
fn many_writers_at_once_lose_nothing_and_leave_no_temporary_file() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path().to_path_buf();
    let threads: Vec<_> = (0..32)
        .map(|t| {
            let d = d.clone();
            std::thread::spawn(move || {
                for i in 0..8 {
                    let n = note(&format!("t{t}-{i}"));
                    note_at(&d, Phase::Wait, &n, NOW + i).unwrap();
                    note_at(&d, Phase::Run, &n, NOW + 100 + i).unwrap();
                    // Readers run beside the writers and never fail.
                    list_at(&d, NOW + 200).unwrap();
                }
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
    let jobs = list_at(&d, NOW + 200).unwrap();
    assert_eq!(jobs.len(), 256);
    assert!(jobs.iter().all(|j| j.state == OutsideState::Running));
    assert!(jobs.iter().all(|j| j.command.is_some()));
    let tmp = std::fs::read_dir(&d)
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
        .count();
    assert_eq!(tmp, 0);
}

#[test]
fn a_note_is_cheap() {
    // A wrapper pays one note per phase; each is one small file.
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let started = std::time::Instant::now();
    for i in 0..50 {
        note_at(d, Phase::Wait, &note(&format!("p{i}")), NOW).unwrap();
    }
    let per_note = started.elapsed() / 50;
    // Well under the wrapper's budget (50 ms for the whole call).
    assert!(per_note.as_millis() < 20, "{per_note:?} per note");
}

#[test]
fn a_dead_wrapper_is_dropped_and_its_files_pruned() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let gone = Note {
        pid: dead_pid(),
        ..note("dead")
    };
    note_at(d, Phase::Wait, &note("alive"), NOW).unwrap();
    note_at(d, Phase::Wait, &gone, NOW).unwrap();
    note_at(d, Phase::Run, &gone, NOW + 1).unwrap();
    let ids: Vec<String> = list_at(d, NOW + 2)
        .unwrap()
        .into_iter()
        .map(|j| j.id)
        .collect();
    assert_eq!(ids, ["alive"]);
    // Reading deleted nothing; a `wait` prunes.
    assert!(d.join("dead.run.json").exists());
    note_at(d, Phase::Wait, &note("next"), NOW + 3).unwrap();
    assert!(!d.join("dead.wait.json").exists());
    assert!(!d.join("dead.run.json").exists());
    assert!(d.join("alive.wait.json").exists());
}

#[test]
fn a_reused_pid_does_not_keep_a_dead_wrapper_alive() {
    // Our own pid, recorded with another start time: a process that had
    // this pid before.
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    note_at(d, Phase::Wait, &note("reused"), NOW).unwrap();
    let path = d.join("reused.wait.json");
    let mut mark: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert!(mark["pid_start"].is_u64(), "{mark}");
    mark["pid_start"] = serde_json::json!(mark["pid_start"].as_u64().unwrap() + 1);
    std::fs::write(&path, serde_json::to_vec(&mark).unwrap()).unwrap();
    assert!(list_at(d, NOW + 1).unwrap().is_empty());
}

#[test]
fn ended_jobs_stay_a_while_then_go_and_are_bounded() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    // An ended job stays shown even after its wrapper is gone.
    let gone = Note {
        pid: dead_pid(),
        ..note("e0")
    };
    note_at(d, Phase::Wait, &gone, NOW).unwrap();
    note_at(d, Phase::End, &gone, NOW + 1_000).unwrap();
    assert_eq!(list_at(d, NOW + 2_000).unwrap().len(), 1);
    assert!(
        list_at(d, NOW + 1_000 + ENDED_KEEP_MS + 1)
            .unwrap()
            .is_empty()
    );
    // More than MAX_ENDED ended jobs: the most recent are kept.
    for i in 0..(MAX_ENDED as u64 + 8) {
        let n = note(&format!("e{}", i + 1));
        note_at(d, Phase::Wait, &n, NOW + i).unwrap();
        note_at(d, Phase::End, &n, NOW + 10_000 + i).unwrap();
    }
    let shown = list_at(d, NOW + 20_000).unwrap();
    assert_eq!(shown.len(), MAX_ENDED);
    assert!(shown.iter().all(|j| j.id != "e1" && j.id != "e0"));
    note_at(d, Phase::Wait, &note("trigger"), NOW + 20_000).unwrap();
    let ended_files = std::fs::read_dir(d)
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().ends_with(".end.json"))
        .count();
    assert_eq!(ended_files, MAX_ENDED);
}

#[test]
fn the_directory_is_bounded_to_max_jobs() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    for i in 0..(MAX_JOBS as u64 + 10) {
        note_at(d, Phase::Wait, &note(&format!("b{i:04}")), NOW + i).unwrap();
    }
    let jobs = list_at(d, NOW + 10_000).unwrap();
    assert_eq!(jobs.len(), MAX_JOBS);
    // The oldest went.
    assert!(jobs.iter().all(|j| j.id != "b0000"));
    assert!(jobs.iter().any(|j| j.id == "b0265"));
}

#[test]
fn old_records_go_whatever_the_pid_says() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    note_at(d, Phase::Wait, &note("old"), NOW).unwrap();
    assert!(list_at(d, NOW + MAX_AGE_MS + 1).unwrap().is_empty());
}

#[test]
fn text_is_cut_and_cleaned_and_ids_are_checked() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let long = Note {
        command: vec!["echo".into(), "x".repeat(1000), "a b".into()],
        cwd: Some(PathBuf::from(format!("/{}", "d".repeat(500)))),
        pool: "wd\nfake".into(),
        ..note("long")
    };
    note_at(d, Phase::Wait, &long, NOW).unwrap();
    let j = list_at(d, NOW).unwrap().remove(0);
    assert_eq!(j.command.as_ref().unwrap().chars().count(), MAX_TEXT);
    assert!(j.command.as_ref().unwrap().ends_with('…'));
    assert_eq!(j.cwd.as_ref().unwrap().chars().count(), MAX_TEXT);
    assert_eq!(j.pool, "wd fake");
    for bad in ["", "../x", ".hidden", "a/b", "a b", &"x".repeat(MAX_ID + 1)] {
        assert!(note_at(d, Phase::Wait, &note(bad), NOW).is_err(), "{bad:?}");
    }
    // A file that is not a record is ignored.
    std::fs::write(d.join("junk.wait.json"), "not json").unwrap();
    std::fs::write(d.join("README"), "x").unwrap();
    assert_eq!(list_at(d, NOW).unwrap().len(), 1);
    // A missing directory is no jobs, and reading does not create it.
    let missing = d.join("nope");
    assert!(list_at(&missing, NOW).unwrap().is_empty());
    assert!(!missing.exists());
}

#[test]
fn the_session_comes_from_the_folder_or_the_command() {
    let s = |cwd: &str, cmd: &[&str]| {
        session_of(
            Some(Path::new(cwd)),
            &cmd.iter().map(|w| w.to_string()).collect::<Vec<_>>(),
        )
    };
    assert_eq!(
        s(
            "/home/u/.cache/claude-tmp/claude-1000/-mnt-4tb-LamQuant/f755562f-c503-4466/scratchpad",
            &["cargo", "test"]
        )
        .as_deref(),
        Some("claude LamQuant f755562f")
    );
    assert_eq!(
        s(
            "/mnt/4tb/LamQuant",
            &[
                "env",
                "TMPDIR=/home/u/.cache/claude-tmp/claude-1000/-mnt-4tb-blut/0123456789ab/x"
            ]
        )
        .as_deref(),
        Some("claude blut 01234567")
    );
    assert_eq!(
        s("/mnt/4tb/tmp/blut-worktrees/outside-jobs/crates/x", &[]).as_deref(),
        Some("blut/outside-jobs")
    );
    assert_eq!(
        s("/mnt/4tb/LamQuant/.claude/worktrees/agent-1", &[]).as_deref(),
        Some("LamQuant/agent-1")
    );
    assert_eq!(
        s("/home/u/Projects/WMD/worktrees/feat", &[]).as_deref(),
        Some("WMD/feat")
    );
    assert_eq!(
        s("/home/u/Projects/HPR/code", &[]).as_deref(),
        Some("HPR/code")
    );
    assert_eq!(session_of(None, &[]), None);
    // An explicit session wins.
    let dir = tempfile::tempdir().unwrap();
    let given = Note {
        session: Some("ci run 42".into()),
        ..note("given")
    };
    note_at(dir.path(), Phase::Wait, &given, NOW).unwrap();
    let j = list_at(dir.path(), NOW).unwrap().remove(0);
    assert_eq!(j.session.as_deref(), Some("ci run 42"));
}

/// The files that may name the outside jobs: this module, the CLI's local
/// views, the TUI's queue view and blut-web's local view for the box owner
/// (and its route). Nothing else does, so no export, notifier, sidecar,
/// typed view or wire type can carry one (docs/EXPORT_BOUNDARY.md §11).
const MAY_NAME_OUTSIDE_JOBS: &[&str] = &[
    "src/queue/outside.rs",
    "src/queue/outside_tests.rs",
    "src/queue/mod.rs",
    "src/queue/render.rs",
    "src/cli/queue/mod.rs",
    "src/cli/queue/outside.rs",
    "src/cli/queue/status.rs",
    "src/cli/queue/view.rs",
    "src/cli/json_schema_tests.rs",
    "crates/blut-tui/src/queue_view.rs",
    "crates/blut-tui/src/queue_view_tests.rs",
    "crates/blut-tui/src/refresh.rs",
    "crates/blut-web/src/host/local.rs",
    "crates/blut-web/src/host/mod.rs",
];

/// What names them in code.
const OUTSIDE_NAMES: &[&str] = &[
    "queue::outside",
    "outside::list",
    "outside::note",
    "OutsideJob",
    "OutsideList",
    "OutsideSource",
    "outside_table",
    "outside_rows",
    "OUTSIDE_HEADING",
    "OUTSIDE_SCHEMA",
    "blut.outside-jobs",
];

/// Every `.rs` file under `dir`, relative to `root`.
fn rust_files(root: &Path, dir: &Path, out: &mut Vec<String>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            rust_files(root, &path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            let rel = path.strip_prefix(root).unwrap().to_string_lossy();
            out.push(rel.replace('\\', "/"));
        }
    }
}

/// The sources outside `allowed` that name an outside job, with the name.
fn naming_outside_jobs(root: &Path, allowed: &[&str]) -> Vec<String> {
    let mut files = Vec::new();
    rust_files(root, &root.join("src"), &mut files);
    for krate in std::fs::read_dir(root.join("crates")).unwrap().flatten() {
        rust_files(root, &krate.path().join("src"), &mut files);
    }
    assert!(files.len() > 300, "{} sources", files.len());
    let mut found = Vec::new();
    for file in files {
        if allowed.contains(&file.as_str()) {
            continue;
        }
        let text = std::fs::read_to_string(root.join(&file)).unwrap_or_default();
        for name in OUTSIDE_NAMES {
            if text.contains(name) {
                found.push(format!("{file}: {name}"));
            }
        }
    }
    found
}

#[test]
fn outside_jobs_are_named_only_by_the_local_views() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let found = naming_outside_jobs(root, MAY_NAME_OUTSIDE_JOBS);
    assert!(
        found.is_empty(),
        "outside jobs are local only: no export, notifier, sidecar or wire type may name \
         them (docs/EXPORT_BOUNDARY.md §11):\n{}",
        found.join("\n")
    );
    for file in MAY_NAME_OUTSIDE_JOBS {
        assert!(root.join(file).is_file(), "{file} is gone: drop it here");
    }
    // The guard can fail: a planted reference in an export file is found.
    let plant = tempfile::tempdir().unwrap();
    let p = plant.path();
    std::fs::create_dir_all(p.join("src/export")).unwrap();
    std::fs::create_dir_all(p.join("crates/blut-web/src")).unwrap();
    std::fs::create_dir_all(p.join("crates/blut-notify/src")).unwrap();
    for i in 0..301 {
        std::fs::write(p.join(format!("src/filler{i}.rs")), "").unwrap();
    }
    std::fs::write(
        p.join("src/export/cloud.rs"),
        "let jobs = crate::queue::outside::list();",
    )
    .unwrap();
    std::fs::write(
        p.join("crates/blut-web/src/queue.rs"),
        "fn f(j: &OutsideJob) {}",
    )
    .unwrap();
    std::fs::write(
        p.join("crates/blut-notify/src/lib.rs"),
        "send(render::outside_table(&j, now));",
    )
    .unwrap();
    let mut planted = naming_outside_jobs(p, MAY_NAME_OUTSIDE_JOBS);
    planted.sort();
    assert_eq!(
        planted,
        [
            "crates/blut-notify/src/lib.rs: outside_table",
            "crates/blut-web/src/queue.rs: OutsideJob",
            "src/export/cloud.rs: outside::list",
            "src/export/cloud.rs: queue::outside",
        ]
    );
}
