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
        // P14 records measured footprints on release: the sandbox's own.
        sandbox.set("BLUT_FOOTPRINT_PATH", root.join("footprints.json"));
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

/// A presence hold is the ledger's own, so its verdict carries it: the
/// node's `stage_held` and the events log say why it waits. The present
/// bake-off of 2026-12-31 held an 8G node under a 6G `present` profile for
/// 60 minutes with an empty hold list, so nothing said why the queue stood.
/// The hold comes back as the next poll's prior holds, and must not outlive
/// the profile that made it.
#[cfg(unix)]
#[test]
fn a_presence_hold_is_in_the_verdict_and_ends_with_its_profile() {
    let broker = "[queue]\nlegacy_gpu_lock = false\n\n\
                  [queue.capacity]\ncpu = 32\nram = \"64G\"\ngpu = 0\n\n\
                  [presence]\ntick_secs = 10\n\
                  [presence.profiles.present]\nclasses = [\"ci\", \"batch\"]\nram = \"6G\"\n";
    let sb = Sandbox::new(broker);
    let ledger = sb.ledger();
    let rules =
        |holds: &[HoldReason]| -> Vec<String> { holds.iter().map(|h| h.rule.clone()).collect() };
    // No presence.json: unknown, which runs the `present` profile.
    let q = query("big", "cpu=1,ram=8G", QueueClass::Ci);
    let HostVerdict::Hold(first) = ledger.try_admit(&q, &[]) else {
        panic!("8G cannot fit a 6G profile");
    };
    assert_eq!(rules(&first), ["presence.ram"], "{first:?}");
    assert_eq!(first[0].kind, HoldKind::Presence);
    assert!(first[0].to_string().contains("needs 8G"), "{}", first[0]);
    let events =
        std::fs::read_to_string(sb.dir.path().join("admission").join(EVENTS)).unwrap_or_default();
    assert!(
        events.contains("presence.ram"),
        "the events log names the hold: {events}"
    );
    // The executor passes the last verdict back: still one presence hold.
    let HostVerdict::Hold(again) = ledger.try_admit(&q, &first) else {
        panic!("still held while present");
    };
    assert_eq!(rules(&again), ["presence.ram"], "{again:?}");

    // The owner leaves: the next poll, given the stale hold, admits.
    let now = now_ms();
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
    match ledger.try_admit(&q, &again) {
        HostVerdict::Admit(lease) => drop(lease),
        other => panic!("admitted once away, not {other:?}"),
    }
}

// ── Memory admission (P14) ──────────────────────────────────────────────
/// P15 (owner decision of 2027-01-01): the 2026-12-31 present bake-off held
/// its 8-12G nodes under a 6G present cap for the whole window. Present now
/// budgets what is free less the desktop's reserve, read at each admission:
/// big nodes start while the desktop leaves room, wait when it grows, and
/// start once the owner leaves; the leases already running are untouched.
/// With `[queue.capacity] ram` set, presence still reads the host.
#[cfg(unix)]
#[test]
fn present_admits_by_free_memory_less_the_desktop_reserve() {
    let probed = "[queue]\nlegacy_gpu_lock = false\n\n[queue.capacity]\ncpu = 64\ngpu = 0\n";
    let present = "\n[presence]\ntick_secs = 10\n\
                   [presence.profiles.present]\nclasses = [\"ci\", \"batch\"]\ncpu = \"40%\"\n";
    let sb = Sandbox::new(&format!("{probed}{present}"));
    let admission = sb.dir.path().join("admission");
    let ledger = sb.ledger();
    let reading = |available: u64| {
        crate::broker::mem_admit::set_meminfo_for_test(
            &admission,
            crate::broker::mem_admit::MemInfo {
                total: 64 * GIB,
                available: available * GIB,
            },
        )
    };
    let presence_ram = |v: &HostVerdict| -> Vec<HoldReason> {
        match v {
            HostVerdict::Hold(holds) => holds
                .iter()
                .filter(|h| h.rule == "presence.ram")
                .cloned()
                .collect(),
            _ => Vec::new(),
        }
    };
    // No presence.json: unknown, which runs the present profile. The
    // desktop uses 20G: two 12G nodes start (20 + 24 fits 64 - 8).
    let first = {
        let _r = reading(44);
        let a = match ledger.try_admit(&query("a", "cpu=1,ram=12G", QueueClass::Ci), &[]) {
            HostVerdict::Admit(lease) => lease,
            other => panic!("a 12G node starts while present: {other:?}"),
        };
        let b = match ledger.try_admit(&query("b", "cpu=1,ram=12G", QueueClass::Ci), &[]) {
            HostVerdict::Admit(lease) => lease,
            other => panic!("a second 12G node starts beside it: {other:?}"),
        };
        (a, b)
    };
    // The desktop grows to 30G: 30 + 24 + 8 = 62 fits the box (64 - 2) but
    // not the desktop's reserve (64 - 8): the node waits on presence.ram,
    // and the two running leases are not touched.
    let q = query("c", "cpu=1,ram=8G", QueueClass::Ci);
    {
        let _r = reading(34);
        let held = ledger.try_admit(&q, &[]);
        let ram = presence_ram(&held);
        assert_eq!(ram.len(), 1, "{held:?}");
        assert_eq!((ram[0].current, ram[0].limit), (Some(54.0), Some(56.0)));
        assert!(
            matches!(&held, HostVerdict::Hold(h) if h.iter().all(|h| h.rule != "capacity.ram")),
            "the box itself has room: {held:?}"
        );
        assert_eq!(
            queue_entries()
                .unwrap()
                .iter()
                .filter(|e| e.state == QueueEntryState::Leased)
                .count(),
            2,
            "nothing running is revoked"
        );
        // The owner leaves: the box's rule alone admits it.
        let now = now_ms();
        std::fs::write(
            admission.join("presence_override.json"),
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
        match ledger.try_admit(&q, &held_holds(&held)) {
            HostVerdict::Admit(lease) => drop(lease),
            other => panic!("admitted once away, not {other:?}"),
        }
    }
    drop(first);
    drop(ledger);
    drop(sb);

    // The owner's `[queue.capacity] ram`: the box reads nothing outside
    // BLUT, but the present budget does.
    let fixed = Sandbox::new(&format!("{probed}ram = \"60G\"\n{present}"));
    let ledger = fixed.ledger();
    let _r = crate::broker::mem_admit::set_meminfo_for_test(
        &fixed.dir.path().join("admission"),
        crate::broker::mem_admit::MemInfo {
            total: 64 * GIB,
            available: 10 * GIB,
        },
    );
    let held = ledger.try_admit(&query("d", "cpu=1,ram=4G", QueueClass::Ci), &[]);
    assert_eq!(presence_ram(&held).len(), 1, "54 + 4 > 56: {held:?}");
    // Interactive work is never held for it.
    assert!(matches!(
        ledger.try_admit(&query("e", "cpu=1,ram=4G", QueueClass::Interactive), &[]),
        HostVerdict::Admit(_)
    ));
}

#[cfg(unix)]
fn held_holds(v: &HostVerdict) -> Vec<HoldReason> {
    match v {
        HostVerdict::Hold(holds) => holds.clone(),
        _ => Vec::new(),
    }
}

#[cfg(unix)]
const GIB: u64 = 1 << 30;

#[cfg(unix)]
fn ram_holds(verdict: &HostVerdict) -> Vec<HoldReason> {
    match verdict {
        HostVerdict::Hold(holds) => holds
            .iter()
            .filter(|h| h.rule == "capacity.ram")
            .cloned()
            .collect(),
        _ => Vec::new(),
    }
}

/// A node with no `ram=` is billed `default_ram` and waits, never refused,
/// until it fits; only a footprint above the capacity is refused; `ram =
/// false` turns it off.
#[cfg(unix)]
#[test]
fn memory_admission_bills_the_default_and_waits_rather_than_refuses() {
    let host = "[queue]\nlegacy_gpu_lock = false\n\n\
                [queue.capacity]\ncpu = 64\nram = \"5G\"\ngpu = 0\n";
    let sb = Sandbox::new(host);
    let ledger = sb.ledger();
    let HostVerdict::Admit(a) = ledger.try_admit(&query("a", "cpu=1", QueueClass::Batch), &[])
    else {
        panic!("2G of 5G fits");
    };
    assert!(a.ram_admitted, "the ledger admitted its memory");
    let HostVerdict::Admit(_b) = ledger.try_admit(&query("b", "cpu=1", QueueClass::Ci), &[]) else {
        panic!("4G of 5G fits");
    };
    let c = query("c", "cpu=1", QueueClass::Batch);
    let held = ledger.try_admit(&c, &[]);
    let ram = ram_holds(&held);
    assert_eq!(ram.len(), 1, "{held:?}");
    assert_eq!((ram[0].current, ram[0].limit), (Some(4.0), Some(5.0)));
    // Declared needs are billed as declared: 6G can never fit, and says so.
    match ledger.try_admit(&query("huge", "ram=6G", QueueClass::Batch), &[]) {
        HostVerdict::Refuse(why) => assert!(why.contains("RAM capacity"), "{why}"),
        other => panic!("refused, not {other:?}"),
    }
    // The ticket's entry keeps what was declared and what was billed.
    let tickets = read_entries(&sb.dir.path().join("admission").join(TICKETS));
    let (_, entry) = tickets.iter().find(|(_, e)| e.job_id == "c").unwrap();
    assert_eq!(entry.needs.ram_bytes, 0);
    assert_eq!(entry.ram_billed, Some(2 * GIB));
    drop(a);
    assert!(matches!(ledger.try_admit(&c, &[]), HostVerdict::Admit(_)));
    drop(ledger);
    drop(sb);

    // ram = false: nothing waits for memory.
    let off = Sandbox::new(&format!("{host}\n[queue.admission]\nram = false\n"));
    let ledger = off.ledger();
    let leases: Vec<_> = (0..4)
        .map(|i| {
            match ledger.try_admit(&query(&format!("n{i}"), "cpu=1", QueueClass::Batch), &[]) {
                HostVerdict::Admit(lease) => lease,
                other => panic!("n{i}: {other:?}"),
            }
        })
        .collect();
    assert_eq!(leases.len(), 4);
    assert!(
        leases.iter().all(|l| !l.ram_admitted),
        "a class with ram = false has its memory admitted by no one"
    );
}

/// With the RAM capacity probed, what is in use outside BLUT's leases
/// (`MemTotal - MemAvailable`) counts against it, from the reading that
/// admits; with `[queue.capacity] ram` set, nothing outside is read.
#[cfg(unix)]
#[test]
fn memory_in_use_outside_blut_holds_a_node_until_it_is_free() {
    let probed = "[queue]\nlegacy_gpu_lock = false\n\n[queue.capacity]\ncpu = 64\ngpu = 0\n";
    let sb = Sandbox::new(probed);
    let admission = sb.dir.path().join("admission");
    let ledger = sb.ledger();
    // Declared: it waits for room beside the outside use.
    let q = query("a", "cpu=1,ram=2G", QueueClass::Ci);
    {
        // 10G, 7G in use: capacity 8G (the 2G reserve), 7 + 2 > 8.
        let _reading = crate::broker::mem_admit::set_meminfo_for_test(
            &admission,
            crate::broker::mem_admit::MemInfo {
                total: 10 * GIB,
                available: 3 * GIB,
            },
        );
        let held = ledger.try_admit(&q, &[]);
        let ram = ram_holds(&held);
        assert_eq!(ram.len(), 1, "{held:?}");
        assert_eq!(ram[0].limit, Some(8.0));
        assert!(
            ram[0]
                .reason
                .as_deref()
                .unwrap_or_default()
                .contains("7G of it is in use outside BLUT"),
            "{:?}",
            ram[0].reason
        );
        // M1: billed the 2G default (an estimate), with no BLUT lease
        // holding RAM, a node runs alone rather than waiting on the outside
        // use, which may never drop. (The declared node, ahead of it,
        // leaves first: until it starts, it is the one the queue waits for.)
        ledger.withdraw(&q);
        let undeclared = query("u", "cpu=1", QueueClass::Ci);
        let HostVerdict::Admit(alone) = ledger.try_admit(&undeclared, &[]) else {
            panic!("an estimate-billed node runs alone");
        };
        assert!(
            !alone.ram_admitted,
            "run alone, its memory was not admitted: a mesh worker checks it itself"
        );
        // While it runs, it holds RAM: the next one waits.
        let next = ledger.try_admit(&query("v", "cpu=1", QueueClass::Ci), &[]);
        assert_eq!(ram_holds(&next).len(), 1, "{next:?}");
        drop(alone);
        ledger.withdraw(&query("v", "cpu=1", QueueClass::Ci));
    }
    {
        // 5G in use: 5 + 2 fits 8.
        let _reading = crate::broker::mem_admit::set_meminfo_for_test(
            &admission,
            crate::broker::mem_admit::MemInfo {
                total: 10 * GIB,
                available: 5 * GIB,
            },
        );
        assert!(matches!(ledger.try_admit(&q, &[]), HostVerdict::Admit(_)));
    }
    drop(ledger);
    drop(sb);

    // The owner's number: the same reading is not consulted.
    let fixed = Sandbox::new(&format!("{probed}ram = \"8G\"\n"));
    let _reading = crate::broker::mem_admit::set_meminfo_for_test(
        &fixed.dir.path().join("admission"),
        crate::broker::mem_admit::MemInfo {
            total: 10 * GIB,
            available: GIB,
        },
    );
    assert!(matches!(
        fixed
            .ledger()
            .try_admit(&query("b", "cpu=1", QueueClass::Ci), &[]),
        HostVerdict::Admit(_)
    ));
}

/// A node's measured peak is recorded for its step when its lease is
/// released, and the step's next node is billed it; an OOM kill raises the
/// next footprint above where it died.
#[cfg(unix)]
#[test]
fn a_released_lease_teaches_its_step_its_footprint() {
    let host = "[queue]\nlegacy_gpu_lock = false\n\n\
                [queue.capacity]\ncpu = 64\nram = \"16G\"\ngpu = 0\n";
    let sb = Sandbox::new(host);
    let ledger = sb.ledger();
    let step = |job: &str| {
        query(job, "cpu=1", QueueClass::Batch)
            .with_label(Some("build".to_string()))
            .with_step(Some("plan|0-stage|aa".to_string()))
    };
    let usage = |job: &str, peak: u64, ooms: u64, exit: i32| {
        let dir = crate::paths::job_dir(job)
            .unwrap()
            .join("logs/0-stage/attempt-1");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("usage.json"),
            serde_json::json!({
                "peak_ram_bytes": peak, "oom_kills": ooms, "exit_code": exit, "wall_ms": 1
            })
            .to_string(),
        )
        .unwrap();
    };
    let billed = |job: &str| {
        read_entries(&sb.dir.path().join("admission").join(LEASES))
            .into_iter()
            .find(|(_, e)| e.job_id == job)
            .and_then(|(_, e)| e.ram_billed)
    };
    let HostVerdict::Admit(first) = ledger.try_admit(&step("j1"), &[]) else {
        panic!("admitted");
    };
    assert_eq!(billed("j1"), Some(2 * GIB), "nothing known: the default");
    usage("j1", 5 * GIB, 0, 0);
    drop(first);
    let HostVerdict::Admit(second) = ledger.try_admit(&step("j2"), &[]) else {
        panic!("admitted");
    };
    assert_eq!(billed("j2"), Some(5 * GIB), "the measured peak");
    usage("j2", 6 * GIB, 1, 137);
    drop(second);
    let HostVerdict::Admit(third) = ledger.try_admit(&step("j3"), &[]) else {
        panic!("admitted");
    };
    let after_oom = billed("j3").unwrap();
    assert!(after_oom > 6 * GIB, "above where it died: {after_oom}");
    // j3 failed early, at 1G: that proves nothing, and lowers nothing.
    usage("j3", GIB, 0, 1);
    drop(third);
    let HostVerdict::Admit(fourth) = ledger.try_admit(&step("j4"), &[]) else {
        panic!("admitted");
    };
    assert_eq!(billed("j4"), Some(after_oom), "a failed run lowers nothing");
    drop(fourth);
    // Another node learns nothing from this one, though its label is the
    // same (M2: a step is a node's identity, not its display text).
    let other = query("o", "cpu=1", QueueClass::Batch)
        .with_label(Some("build".to_string()))
        .with_step(Some("plan|1-stage|bb".to_string()));
    let HostVerdict::Admit(o) = ledger.try_admit(&other, &[]) else {
        panic!("admitted");
    };
    assert_eq!(billed("o"), Some(2 * GIB));
    // Its small clean run does not replace the first node's bound.
    usage("o", 20 << 20, 0, 0);
    drop(o);
    let HostVerdict::Admit(fifth) = ledger.try_admit(&step("j5"), &[]) else {
        panic!("admitted");
    };
    assert_eq!(
        billed("j5"),
        Some(after_oom),
        "another node's run replaced nothing"
    );
    drop(fifth);
    // A node with no identity is billed the default and teaches nothing.
    let anonymous = query("n", "cpu=1", QueueClass::Batch).with_label(Some("build".to_string()));
    let HostVerdict::Admit(n) = ledger.try_admit(&anonymous, &[]) else {
        panic!("admitted");
    };
    assert_eq!(billed("n"), Some(2 * GIB));
    usage("n", 9 * GIB, 0, 0);
    drop(n);
    let HostVerdict::Admit(_again) = ledger.try_admit(&anonymous.clone(), &[]) else {
        panic!("admitted");
    };
    assert_eq!(billed("n"), Some(2 * GIB));
}
