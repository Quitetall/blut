// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Regression tests for the ledger defects the S7 blender found: #230 (an
//! event appended after a partial line is lost), #231 (a failed entry write
//! leaves its temp file behind, and a killed writer's temp file is never
//! removed) and #233 (a superseded waiting job ends failed instead of
//! cancelled).

use super::*;

fn no_space() -> std::io::Error {
    std::io::Error::other("No space left on device (test)")
}

fn event_lines(dir: &Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(dir.join(EVENTS))
        .unwrap()
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect()
}

/// #230: a writer killed mid-record leaves `events.jsonl` without a final
/// newline. The next record still starts on a line of its own, so readers
/// see it.
#[test]
fn an_event_appended_after_a_partial_line_is_kept() {
    let dir = tempfile::tempdir().unwrap();
    append_event(
        dir.path(),
        serde_json::json!({"event": "admit", "job_id": "a"}),
    );
    let mut f = OpenOptions::new()
        .append(true)
        .open(dir.path().join(EVENTS))
        .unwrap();
    f.write_all(br#"{"event":"admit","job_id":"trunc"#).unwrap();
    drop(f);
    append_event(
        dir.path(),
        serde_json::json!({"event": "admit", "job_id": "b"}),
    );
    let jobs: Vec<_> = event_lines(dir.path())
        .iter()
        .map(|e| e["job_id"].as_str().unwrap_or_default().to_string())
        .collect();
    assert_eq!(
        jobs,
        ["a", "b"],
        "the record after the partial line is lost"
    );
    let text = std::fs::read_to_string(dir.path().join(EVENTS)).unwrap();
    assert!(text.ends_with('\n'), "{text:?}");
}

/// #230: a record whose write fails part-way (a full disk) leaves nothing
/// behind: the file is cut back to where it was.
#[test]
fn a_failed_event_write_leaves_no_partial_record() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(EVENTS);
    append_event(
        dir.path(),
        serde_json::json!({"event": "admit", "job_id": "a"}),
    );
    let before = std::fs::read(&path).unwrap();
    let failed = append_line(&path, r#"{"event":"admit","job_id":"b"}"#, |f, bytes| {
        f.write_all(&bytes[..bytes.len() / 2])?;
        Err(no_space())
    });
    assert!(failed.is_err());
    assert_eq!(
        std::fs::read(&path).unwrap(),
        before,
        "a partial record stays"
    );
}

/// #230: an empty file gets no leading newline.
#[test]
fn the_first_event_starts_the_file() {
    let dir = tempfile::tempdir().unwrap();
    append_event(dir.path(), serde_json::json!({"event": "admit"}));
    let text = std::fs::read_to_string(dir.path().join(EVENTS)).unwrap();
    assert_eq!(text, "{\"event\":\"admit\"}\n");
}

fn dot_files(dir: &Path) -> Vec<String> {
    std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with('.'))
        .collect()
}

/// #231: an entry write that fails (ENOSPC part-way through the temp file)
/// reports the error and leaves no temp file behind.
#[test]
fn a_failed_entry_write_leaves_no_temp_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("1-job-0.json");
    let entry = Entry::ticket(&AdmissionQuery::new("job", 0, "stage"), 1);
    let failed = write_json_atomic_with(&path, &entry, |tmp, body| {
        std::fs::write(tmp, &body[..body.len() / 2])?;
        Err(no_space())
    });
    let message = failed.unwrap_err().to_string();
    assert!(message.contains("No space left"), "{message}");
    assert!(!path.exists());
    assert_eq!(dot_files(dir.path()), Vec::<String>::new());
}

/// A writer killed between an entry's temp file and its rename leaves the
/// temp file behind. Every entry write holds `ledger.lock` until its rename,
/// so a temp file seen under the lock has no writer left: the next scan
/// under the lock removes it, and nothing else.
#[test]
fn a_scan_under_the_lock_removes_the_temp_file_a_killed_writer_left() {
    let dir = tempfile::tempdir().unwrap();
    for sub in [TICKETS, LEASES] {
        let sub = dir.path().join(sub);
        std::fs::create_dir_all(&sub).unwrap();
        // What `write_json_atomic` leaves when its writer dies before the
        // rename: `.<entry>.<pid>.tmp`.
        std::fs::write(sub.join(".1-job-0.json.4194300.tmp"), "{\"job_id\": \"jo").unwrap();
        std::fs::write(sub.join(".keep"), "").unwrap();
        std::fs::write(sub.join("notes.tmp"), "").unwrap();
    }
    let ledger = lock_ledger(dir.path()).unwrap();
    Scan::read(dir.path(), None).collect();
    drop(ledger);
    for sub in [TICKETS, LEASES] {
        let sub = dir.path().join(sub);
        assert_eq!(
            dot_files(&sub),
            vec![".keep".to_string()],
            "{}",
            sub.display()
        );
        assert!(sub.join("notes.tmp").exists(), "{}", sub.display());
    }
}

// ── #233 ──────────────────────────────────────────────────────────────────

/// Points the admission dir, the broker config, the jobs dir and the boot
/// id at a temp dir while held.
#[cfg(unix)]
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

#[cfg(unix)]
impl Sandbox {
    fn new() -> Self {
        let lock = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("broker.toml"),
            "[queue]\nlegacy_gpu_lock = false\n\n[queue.capacity]\ncpu = 4\nram = \"8G\"\ngpu = 0\n",
        )
        .unwrap();
        let mut sandbox = Self {
            dir,
            saved: Vec::new(),
            _lock: lock,
        };
        let root = sandbox.dir.path().to_path_buf();
        sandbox.set("BLUT_ADMISSION_DIR", root.join("admission"));
        sandbox.set("BLUT_BROKER_CONFIG", root.join("broker.toml"));
        sandbox.set("LAMU_TRAIN_JOBS_DIR", root.join("jobs"));
        sandbox.set("BLUT_BOOT_ID", "boot-1".into());
        sandbox.set("BLUT_SYSTEMCTL", root.join("no-systemctl"));
        sandbox
    }

    fn set(&mut self, key: &'static str, value: PathBuf) {
        self.saved.push((key, std::env::var_os(key)));
        // SAFETY: TEST_ENV_LOCK serializes env mutation; restored on drop.
        unsafe { std::env::set_var(key, value) };
    }

    fn root(&self) -> &Path {
        self.dir.path()
    }
}

#[cfg(unix)]
impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..).rev() {
            // SAFETY: TEST_ENV_LOCK is still held.
            unsafe {
                match value {
                    Some(v) => std::env::set_var(key, v),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

/// #233: a waiting job whose own poll finds its supersede marker before the
/// superseder's cancel reaches it ends cancelled, with the supersede on
/// record as its cancel origin, not failed.
#[cfg(unix)]
#[test]
fn a_superseded_waiting_ticket_ends_cancelled_not_refused() {
    use blut_types::sched::{CancelOrigin, SupersedeTag};
    let sb = Sandbox::new();
    let victim = "20261213-104912-431096216";
    let by = "20261213-104912-500642827";
    std::fs::create_dir_all(sb.root().join("jobs").join(victim)).unwrap();
    let ledger = Ledger::new(&crate::config::broker::load().unwrap());
    let q = AdmissionQuery::new(victim, 0, "stage")
        .with_needs("cpu=1".parse().unwrap())
        .with_class(QueueClass::Ci)
        .with_meta(TicketMeta::default().with_supersede(SupersedeTag::new("k", 10)));
    ledger.enqueue(&q);
    // `supersede::mark` of generation 13, under `ledger.lock`, before its
    // `cancel_victims` runs.
    let markers = sb.root().join("admission").join("superseded");
    std::fs::create_dir_all(&markers).unwrap();
    std::fs::write(
        markers.join(format!("{victim}.json")),
        serde_json::to_vec(&serde_json::json!({
            "schema": "blut.ledger.superseded/v1",
            "job_id": victim,
            "by_job": by,
            "key": "k",
            "generation": 10,
            "by_generation": 13,
            "at_ms": 1,
        }))
        .unwrap(),
    )
    .unwrap();

    let verdict = ledger.try_admit(&q, &[]);
    assert!(
        matches!(&verdict, HostVerdict::Cancel(m) if m.contains("superseded")),
        "{verdict:?}"
    );
    assert_eq!(
        crate::cancel_origin::read(victim),
        Some(CancelOrigin::supersede(by))
    );
    let tickets = sb.root().join("admission").join(TICKETS);
    assert!(read_entries(&tickets).is_empty(), "the ticket is withdrawn");
}
