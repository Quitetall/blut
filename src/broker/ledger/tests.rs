// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
use super::*;
use std::time::Duration;

#[cfg(unix)]
use blut_types::queue::Estimate;
use blut_types::sched::LeaseParentRef;

use super::entry::lock_held;
#[cfg(unix)]
use super::lease::RELEASE_HOOK;
use super::lock::LEDGER_DEPTH;

#[test]
fn previous_boot_needs_two_known_boots_that_differ() {
    assert!(is_previous_boot(Some("a"), Some("b")));
    assert!(!is_previous_boot(Some("a"), Some("a")));
    assert!(!is_previous_boot(None, Some("b")));
    assert!(!is_previous_boot(Some("a"), None));
    assert!(!is_previous_boot(None, None));
}

#[test]
fn file_safe_keeps_names_usable() {
    assert_eq!(file_safe("job-1_x.y"), "job-1_x.y");
    assert_eq!(file_safe("a/b c"), "a_b_c");
    assert_eq!(file_safe(&"x".repeat(200)).len(), 96);
}

#[test]
fn entries_round_trip_and_skip_junk() {
    let dir = tempfile::tempdir().unwrap();
    let q = AdmissionQuery::new("job", 3, "stage")
        .with_needs(ResourceNeeds::new().with_cpu_millis(1500).with_pool("p", 1))
        .with_class(QueueClass::Ci);
    let entry = Entry::ticket(&q, 42);
    write_json_atomic(&dir.path().join("t.json"), &entry).unwrap();
    std::fs::write(dir.path().join("junk.json"), "{").unwrap();
    std::fs::write(dir.path().join(".hidden.json"), "{}").unwrap();
    let read = read_entries(dir.path());
    assert_eq!(read.len(), 1);
    assert_eq!(read[0].1, entry);
    assert_eq!(read[0].1.waiting(&read[0].0).id, "t");
    let grant = entry.grant();
    assert_eq!(grant.cpu_millis, 1500);
    assert_eq!(grant.pools.get("p"), Some(&1));
}

#[test]
fn lock_held_tells_a_held_lock_from_a_free_or_missing_one() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("x.lock");
    assert!(!lock_held(&path), "missing");
    let guard = try_lock_file(&path).unwrap().expect("free");
    assert!(lock_held(&path), "held through another handle");
    drop(guard);
    assert!(!lock_held(&path), "free again");
}

#[test]
fn events_rotate_at_the_size_limit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(EVENTS);
    std::fs::write(&path, vec![b'x'; EVENTS_ROTATE_BYTES as usize]).unwrap();
    append_event(dir.path(), serde_json::json!({"event": "admit"}));
    assert!(dir.path().join(format!("{EVENTS}.1")).exists());
    let fresh = std::fs::read_to_string(&path).unwrap();
    assert_eq!(fresh.lines().count(), 1, "{fresh}");
}

#[test]
fn ledger_lock_is_reentrant_on_one_thread() {
    let dir = tempfile::tempdir().unwrap();
    let outer = lock_ledger(dir.path()).unwrap();
    let inner = lock_ledger(dir.path()).unwrap();
    drop(inner);
    drop(outer);
    assert_eq!(LEDGER_DEPTH.get(), 0);
    let again = lock_ledger(dir.path()).unwrap();
    drop(again);
}

/// Points the admission dir, the broker config, the jobs dir and the
/// boot id at a temp dir while held.
#[cfg(unix)]
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

#[cfg(unix)]
impl Sandbox {
    fn new(broker: &str) -> Self {
        let lock = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("broker.toml"), broker).unwrap();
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

    fn ledger(&self) -> Ledger {
        Ledger::new(&crate::config::broker::load().unwrap())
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

#[cfg(unix)]
const LIC_HOST: &str = "[pools.lic]\nslots = 1\n\n[queue]\nlegacy_gpu_lock = false\n\n\
                            [queue.capacity]\ncpu = 4\nram = \"8G\"\ngpu = 0\n";

fn query(job: &str, needs: &str, class: QueueClass) -> AdmissionQuery {
    AdmissionQuery::new(job, 0, "stage")
        .with_needs(needs.parse().unwrap())
        .with_class(class)
}

#[cfg(unix)]
#[test]
fn a_backfilled_admission_says_so_on_the_lease_the_entry_and_the_release() {
    use std::cell::RefCell;
    use std::rc::Rc;

    let sb = Sandbox::new(LIC_HOST);
    let ledger = sb.ledger();
    let seen: Rc<RefCell<Vec<(LeaseRelease, bool)>>> = Rc::default();
    let sink = seen.clone();
    RELEASE_HOOK.with(|hook| {
        *hook.borrow_mut() = Some(Box::new(move |rel: &LeaseRelease, existed: bool| {
            sink.borrow_mut().push((rel.clone(), existed));
        }));
    });

    // `a` takes the only pool slot; nothing is ahead of it.
    let holder = query("a", "cpu=1,pool=lic", QueueClass::Interactive)
        .with_meta(
            TicketMeta::new()
                .with_project("p")
                .with_priority(3)
                .unwrap(),
        )
        .with_estimate(Some(Estimate::known(5, 1_000, 2_000, None)))
        .with_timeout_ms(Some(60_000));
    let HostVerdict::Admit(first) = ledger.try_admit(&holder, &[]) else {
        panic!("the first lease is admitted");
    };
    // `h` waits for the slot, unheld, so it is ahead of `s`.
    let head = query("h", "cpu=1,pool=lic", QueueClass::Interactive);
    assert!(matches!(ledger.try_admit(&head, &[]), HostVerdict::Hold(_)));
    let small = query("s", "cpu=1", QueueClass::Batch);
    let HostVerdict::Admit(second) = ledger.try_admit(&small, &[]) else {
        panic!("the small ticket fits beside the reservation");
    };

    let leases = read_entries(&sb.dir.path().join("admission").join(LEASES));
    let by_job = |job: &str| {
        leases
            .iter()
            .find(|(_, e)| e.job_id == job)
            .map(|(_, e)| e.clone())
            .unwrap()
    };
    assert!(!by_job("a").backfilled, "nothing was ahead of a");
    assert!(by_job("s").backfilled, "h was ahead of s");
    assert!(by_job("s").engine.starts_with(env!("CARGO_PKG_VERSION")));
    let entries = queue_entries().unwrap();
    let entry = |job: &str| entries.iter().find(|e| e.job_id == job).unwrap();
    assert!(entry("s").backfilled);
    assert!(!entry("a").backfilled);
    assert_eq!(
        entry("a").meta.as_ref().and_then(|m| m.project.as_deref()),
        Some("p")
    );
    assert!(entry("a").engine.is_some());

    drop(second);
    drop(first);
    RELEASE_HOOK.with(|hook| *hook.borrow_mut() = None);
    let seen = seen.borrow();
    assert_eq!(seen.len(), 2);
    let (small_rel, existed) = &seen[0];
    assert!(*existed, "captured before the lease file is removed");
    assert_eq!(small_rel.job_id, "s");
    assert!(small_rel.backfilled);
    let (rel, existed) = &seen[1];
    assert!(*existed);
    assert_eq!(rel.job_id, "a");
    assert_eq!(rel.class, QueueClass::Interactive);
    assert_eq!(
        rel.needs,
        "cpu=1,pool=lic".parse::<ResourceNeeds>().unwrap()
    );
    assert_eq!(rel.meta.priority, 3);
    assert_eq!(rel.meta.project.as_deref(), Some("p"));
    assert_eq!(rel.p80_ms, Some(2_000));
    assert_eq!(rel.timeout_ms, Some(60_000));
    assert!(!rel.backfilled);
    assert_eq!(rel.capacity.cpu_millis, 4_000);
    assert_eq!(rel.capacity.pools.get("lic"), Some(&1));
    assert!(rel.released_ms >= rel.admitted_ms);
    ledger.withdraw(&head);
}

#[test]
fn a_legacy_ticket_parses_with_defaults_and_writes_back_the_same() {
    let legacy = r#"{
  "schema": "blut.ledger.ticket/v1",
  "job_id": "j",
  "node_idx": 0,
  "stage": "s",
  "class": "batch",
  "needs": {
    "cpu_millis": 1000,
    "ram_bytes": 0,
    "gpu": {
      "count": 0,
      "min_vram_mib": 0
    },
    "io": null,
    "pools": {}
  },
  "enqueued_ms": 5,
  "pid": 1,
  "boot_id": "b",
  "host": "h"
}"#;
    let entry: Entry = serde_json::from_str(legacy).unwrap();
    assert!(entry.meta.is_empty());
    assert!(entry.estimate.is_none() && entry.parent.is_none() && !entry.backfilled);
    assert!(entry.engine.is_empty());
    assert_eq!(serde_json::to_string_pretty(&entry).unwrap(), legacy);
}

#[test]
fn a_nested_entry_holds_only_its_pools() {
    let q = query("n", "cpu=2,ram=1G,gpu=1,pool=lic", QueueClass::Batch)
        .with_parent(Some(LeaseParentRef::new("l", "p", 0)));
    let entry = Entry::ticket(&q, 1);
    let view = entry.lease_view();
    assert_eq!(view.needs, ResourceNeeds::new().with_pool("lic", 1));
    assert!(entry.waiting(Path::new("t.json")).nested);
    let plain = Entry::ticket(&q.clone().with_parent(None), 1);
    assert_eq!(plain.lease_view().needs, plain.needs);
}

#[test]
fn try_lock_ledger_gives_up_when_the_lock_stays_held() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(LEDGER_LOCK);
    let other = try_lock_file(&path).unwrap().expect("free");
    let started = std::time::Instant::now();
    let got = std::thread::scope(|s| {
        s.spawn(|| try_lock_ledger(dir.path(), Duration::from_millis(200)).map(|l| l.is_some()))
            .join()
            .unwrap()
    });
    assert!(!got.unwrap(), "held by another handle");
    assert!(started.elapsed() >= Duration::from_millis(200));
    drop(other);
    let got = std::thread::scope(|s| {
        s.spawn(|| try_lock_ledger(dir.path(), Duration::from_millis(200)).map(|l| l.is_some()))
            .join()
            .unwrap()
    });
    assert!(got.unwrap());
}

/// PT-EST: a lease names the participation profile in force when the node
/// was admitted, so the run history keys the run by it; without
/// `[presence]` it names none.
#[cfg(unix)]
#[test]
fn a_lease_names_the_profile_it_was_admitted_under() {
    let presence = "[presence]\ntick_secs = 10\n\
                    [presence.profiles.present]\nclasses = [\"batch\"]\ncpu = \"50%\"\n";
    let sb = Sandbox::new(&format!("{LIC_HOST}\n{presence}"));
    let ledger = sb.ledger();
    // No presence.json: unknown, which runs the `present` profile.
    let HostVerdict::Admit(lease) = ledger.try_admit(&query("a", "cpu=1", QueueClass::Batch), &[])
    else {
        panic!("admitted");
    };
    assert_eq!(lease.profile.as_deref(), Some("present"));
    drop(lease);

    // An away override: the next admission is under `away`.
    let now = now_ms();
    std::fs::create_dir_all(sb.dir.path().join("admission")).unwrap();
    std::fs::write(
        sb.dir
            .path()
            .join("admission")
            .join("presence_override.json"),
        serde_json::json!({
            "schema": "blut.presence-override/v1",
            "state": "away",
            "set_unix_ms": now,
            "until_unix_ms": now + 600_000,
            "by": "test",
        })
        .to_string(),
    )
    .unwrap();
    let HostVerdict::Admit(lease) = ledger.try_admit(&query("b", "cpu=1", QueueClass::Batch), &[])
    else {
        panic!("admitted");
    };
    assert_eq!(lease.profile.as_deref(), Some("away"));
    drop(lease);
    drop(ledger);
    drop(sb);

    let plain = Sandbox::new(LIC_HOST);
    let HostVerdict::Admit(lease) = plain
        .ledger()
        .try_admit(&query("c", "cpu=1", QueueClass::Batch), &[])
    else {
        panic!("admitted");
    };
    assert_eq!(lease.profile, None, "no [presence], no profile");
}
