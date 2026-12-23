// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Nested launches (0.4 scheduling track, docs/HOST_SCHEDULING.md section
//! S4-nest): a blut launch started by a node's process runs under that
//! node's lease. It takes the parent's class and slice, asks only for pools
//! (the parent's lease already holds its cpu, ram and GPU), and is cancelled
//! and paused with its parent (`jobs::cancel_job`, `pause::pause_job`).
//!
//! - [`child_env`] gives a node's command `BLUT_PARENT_LEASE` (the path of
//!   the node's live lease file), `BLUT_PARENT_JOB` and `BLUT_PARENT_NODE`.
//! - [`parent_lease`] checks that marker in the launch the command starts:
//!   the lease file is in this host's ledger, is the named job's and node's,
//!   is from this boot and is alive. A marker that fails any check gives a
//!   top-level launch and one warning on stderr.
//! - [`children_of`] lists the jobs whose live tickets or leases name a job
//!   as their parent, for the cancel and pause cascades.
//!
//! The child's unit is a sibling of the parent's in the same slice, not a
//! unit inside the parent's cgroup.
//!
//! The ledger's files are read here without `ledger.lock`, as the queue
//! views read them: only the fields below are parsed, and an entry counts as
//! alive exactly as the ledger counts it (its `.lock` is held, or a unit
//! recorded for its node still runs).

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use blut_types::admission::QueueClass;
use blut_types::sched::LeaseParentRef;
use serde::Deserialize;

/// The path of the parent's lease file.
pub(crate) const PARENT_LEASE_ENV: &str = "BLUT_PARENT_LEASE";
/// The parent's job id.
pub(crate) const PARENT_JOB_ENV: &str = "BLUT_PARENT_JOB";
/// The parent's node index.
pub(crate) const PARENT_NODE_ENV: &str = "BLUT_PARENT_NODE";

/// The ledger's directories and lease schema (`broker::ledger`).
const TICKETS: &str = "tickets";
const LEASES: &str = "leases";
const LEASE_SCHEMA: &str = "blut.ledger.lease/v1";

/// The lease this process runs under, as a nested launch.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub(crate) struct ParentLease {
    /// The parent's lease, job and node.
    pub(crate) parent: LeaseParentRef,
    /// The parent's queue class.
    pub(crate) class: QueueClass,
    /// The parent's slice.
    pub(crate) slice: Option<String>,
}

#[cfg(test)]
thread_local! {
    /// A parent lease a test injects on its own thread.
    static TEST_PARENT: std::cell::RefCell<Option<ParentLease>> =
        const { std::cell::RefCell::new(None) };
}

/// Run `f` with `parent` injected as this thread's parent lease.
#[cfg(test)]
pub(crate) fn with_test_parent<T>(parent: ParentLease, f: impl FnOnce() -> T) -> T {
    TEST_PARENT.with(|slot| *slot.borrow_mut() = Some(parent));
    let out = f();
    TEST_PARENT.with(|slot| *slot.borrow_mut() = None);
    out
}

#[cfg(test)]
impl ParentLease {
    /// A parent lease for tests.
    pub(crate) fn for_test(
        parent: LeaseParentRef,
        class: QueueClass,
        slice: Option<String>,
    ) -> Self {
        Self {
            parent,
            class,
            slice,
        }
    }
}

/// The lease this process runs under, when it is a nested launch: the
/// checked marker of [`child_env`]. A marker that fails a check is reported
/// once on stderr and gives `None`, a top-level launch. The answer is kept
/// for the process, so every node of the launch sees the same one.
///
/// Unit tests never read the marker from the environment (a test run inside
/// a blut node would see that node's); they inject one with
/// `with_test_parent`.
pub(crate) fn parent_lease() -> Option<ParentLease> {
    #[cfg(test)]
    {
        TEST_PARENT.with(|slot| slot.borrow().clone())
    }
    #[cfg(not(test))]
    {
        checked(&Marker::from_env()?)
    }
}

/// The variables a node's processes get so a launch they start can find its
/// parent: `BLUT_PARENT_LEASE` (the path of the node's live lease file),
/// `BLUT_PARENT_JOB` and `BLUT_PARENT_NODE`. Empty when the node holds no
/// live ledger lease (no `broker.toml`, or another layer admitted it).
pub(crate) fn child_env(job_id: &str, node_idx: u32) -> Vec<(String, String)> {
    let Ok(dir) = crate::paths::locate_admission_state_dir() else {
        return Vec::new();
    };
    let boot = crate::host_identity::boot_id();
    let Some(lease) = live_lease_of(&dir, job_id, node_idx, boot.as_deref()) else {
        return Vec::new();
    };
    let Some(path) = lease.to_str() else {
        tracing::warn!(
            "nested launches: the lease path {} is not UTF-8; no parent lease is passed down",
            lease.display()
        );
        return Vec::new();
    };
    vec![
        (PARENT_LEASE_ENV.to_string(), path.to_string()),
        (PARENT_JOB_ENV.to_string(), job_id.to_string()),
        (PARENT_NODE_ENV.to_string(), node_idx.to_string()),
    ]
}

/// The jobs launched under a node of `job`: those with a live ticket or
/// lease of this boot whose parent is `job`, in the order they were filed.
/// `job` itself is never one of them.
pub(crate) fn children_of(job: &str) -> Vec<String> {
    let Ok(dir) = crate::paths::locate_admission_state_dir() else {
        return Vec::new();
    };
    children_in(&dir, job, crate::host_identity::boot_id().as_deref())
}

// ── The ledger's files ─────────────────────────────────────────────────────

/// The fields of a ledger ticket or lease file this module reads.
#[derive(Debug, Clone, Deserialize)]
struct EntryFacts {
    schema: String,
    job_id: String,
    node_idx: u32,
    class: QueueClass,
    #[serde(default)]
    enqueued_ms: u64,
    #[serde(default)]
    boot_id: Option<String>,
    #[serde(default)]
    lease_id: Option<String>,
    #[serde(default)]
    admitted_ms: Option<u64>,
    #[serde(default)]
    parent: Option<LeaseParentRef>,
}

impl EntryFacts {
    fn of_this_boot(&self, boot: Option<&str>) -> bool {
        !super::ledger::is_previous_boot(self.boot_id.as_deref(), boot)
    }
}

/// Every parseable entry in `dir` (`*.json`, not dot files), by path.
fn read_entries(dir: &Path) -> Vec<(PathBuf, EntryFacts)> {
    let Ok(read) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out: Vec<(PathBuf, EntryFacts)> = read
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "json") && !is_dot_file(p))
        .filter_map(|p| {
            let text = std::fs::read_to_string(&p).ok()?;
            let entry: EntryFacts = serde_json::from_str(&text).ok()?;
            Some((p, entry))
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn is_dot_file(path: &Path) -> bool {
    path.file_name()
        .is_some_and(|n| n.to_string_lossy().starts_with('.'))
}

/// Whether another handle holds the lock at `path`. No file means not held;
/// a file that cannot be probed counts as held, as the ledger counts it.
fn lock_held(path: &Path) -> bool {
    let file = match std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
    {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return false,
        Err(_) => return true,
    };
    !matches!(crate::fslock::try_lock_exclusive(file), Ok(Some(_)))
}

/// Whether the entry at `json` is alive as the ledger counts it: its
/// `.lock` is held, or a systemd unit recorded for its node still runs for
/// its job (a driver killed with SIGKILL keeps its lease while its unit
/// runs).
fn alive(json: &Path, entry: &EntryFacts) -> bool {
    lock_held(&json.with_extension("lock"))
        || crate::jobs::live_systemd_units_for_node(&entry.job_id, entry.node_idx)
            .is_ok_and(|units| !units.is_empty())
}

/// The file of the live lease of node `node_idx` of `job_id` in this boot,
/// the latest admitted if there are several.
fn live_lease_of(dir: &Path, job_id: &str, node_idx: u32, boot: Option<&str>) -> Option<PathBuf> {
    live_lease_entry(dir, job_id, node_idx, boot).map(|(path, _)| path)
}

/// The newest live lease of `job_id`/`node_idx` of this boot, with its file.
fn live_lease_entry(
    dir: &Path,
    job_id: &str,
    node_idx: u32,
    boot: Option<&str>,
) -> Option<(PathBuf, EntryFacts)> {
    read_entries(&dir.join(LEASES))
        .into_iter()
        .filter(|(_, e)| {
            e.schema == LEASE_SCHEMA
                && e.job_id == job_id
                && e.node_idx == node_idx
                && e.lease_id.is_some()
                && e.of_this_boot(boot)
        })
        .filter(|(path, e)| alive(path, e))
        .max_by_key(|(_, e)| e.admitted_ms)
}

/// The id of the live ledger lease node `node_idx` of `job_id` runs under
/// in the ledger at `dir`, when it holds one (PT-REL: a node acts only on a
/// release request written for its own lease).
pub(crate) fn live_lease_id(dir: &Path, job_id: &str, node_idx: u32) -> Option<String> {
    let boot = crate::host_identity::boot_id();
    live_lease_entry(dir, job_id, node_idx, boot.as_deref()).and_then(|(_, e)| e.lease_id)
}

/// [`children_of`] in the ledger at `dir`.
fn children_in(dir: &Path, job: &str, boot: Option<&str>) -> Vec<String> {
    let mut entries: Vec<(PathBuf, EntryFacts)> = [TICKETS, LEASES]
        .iter()
        .flat_map(|sub| read_entries(&dir.join(sub)))
        .filter(|(_, e)| {
            e.job_id != job
                && e.parent.as_ref().is_some_and(|p| p.job_id == job)
                && e.of_this_boot(boot)
        })
        .collect();
    entries.sort_by(|a, b| (a.1.enqueued_ms, &a.0).cmp(&(b.1.enqueued_ms, &b.0)));
    let mut out: Vec<String> = Vec::new();
    for (path, entry) in entries {
        if !out.contains(&entry.job_id) && alive(&path, &entry) {
            out.push(entry.job_id);
        }
    }
    out
}

// ── The marker ─────────────────────────────────────────────────────────────

/// The three variables of [`child_env`] as a launch sees them.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Marker {
    lease: String,
    job: Option<String>,
    node: Option<String>,
}

impl Marker {
    /// The marker in this process's environment; `None` without
    /// `BLUT_PARENT_LEASE` (or with it empty).
    #[cfg_attr(test, allow(dead_code))]
    fn from_env() -> Option<Self> {
        let lease = std::env::var(PARENT_LEASE_ENV)
            .ok()
            .filter(|v| !v.trim().is_empty())?;
        Some(Self {
            lease,
            job: std::env::var(PARENT_JOB_ENV).ok(),
            node: std::env::var(PARENT_NODE_ENV).ok(),
        })
    }
}

/// The last marker [`checked`] answered, with its answer.
static CHECKED: Mutex<Option<(Marker, Option<ParentLease>)>> = Mutex::new(None);

/// [`check`] once per marker in this process, warning on stderr when it
/// fails.
#[cfg_attr(test, allow(dead_code))]
fn checked(marker: &Marker) -> Option<ParentLease> {
    let mut slot = CHECKED.lock().unwrap_or_else(|p| p.into_inner());
    if let Some((seen, answer)) = slot.as_ref()
        && seen == marker
    {
        return answer.clone();
    }
    let answer = match check(marker) {
        Ok(parent) => Some(parent),
        Err(why) => {
            eprintln!(
                "warning: {PARENT_LEASE_ENV}={}: {why}; this launch is admitted as a top-level \
                 launch, not nested under it",
                marker.lease
            );
            None
        }
    };
    *slot = Some((marker.clone(), answer.clone()));
    answer
}

/// The parent lease `marker` names, checked against this host's ledger and
/// boot, with the slice `broker.toml` maps the parent's class to (the slice
/// the parent's launch took). `Err` says why the marker is stale or forged.
fn check(marker: &Marker) -> Result<ParentLease, String> {
    let dir = crate::paths::locate_admission_state_dir()
        .map_err(|e| format!("this host's ledger cannot be located: {e}"))?;
    let boot = crate::host_identity::boot_id();
    let (parent, class) = validate(marker, &dir.join(LEASES), boot.as_deref())?;
    let slice = crate::config::broker::load()
        .ok()
        .and_then(|cfg| crate::config::broker::pools::slice_for(&cfg, class));
    Ok(ParentLease {
        parent,
        class,
        slice,
    })
}

/// Check `marker` against the ledger's lease directory `leases` in boot
/// `boot`: the lease file is in `leases`, parses as a lease whose id is its
/// file name, is the lease of `BLUT_PARENT_JOB` and `BLUT_PARENT_NODE`, is
/// from this boot, and is alive.
fn validate(
    marker: &Marker,
    leases: &Path,
    boot: Option<&str>,
) -> Result<(LeaseParentRef, QueueClass), String> {
    let path = Path::new(&marker.lease);
    if !path.is_absolute() {
        return Err("not an absolute path".into());
    }
    let in_ledger = match (
        path.parent().map(std::fs::canonicalize),
        std::fs::canonicalize(leases),
    ) {
        (Some(Ok(dir)), Ok(ours)) => dir == ours,
        _ => false,
    };
    if !in_ledger || path.extension().is_none_or(|x| x != "json") || is_dot_file(path) {
        return Err(format!(
            "not a lease file of this host's ledger ({})",
            leases.display()
        ));
    }
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err("the lease has ended (its file is gone)".into());
        }
        Err(e) => return Err(format!("cannot read the lease: {e}")),
    };
    let entry: EntryFacts =
        serde_json::from_str(&text).map_err(|e| format!("not a ledger lease: {e}"))?;
    if entry.schema != LEASE_SCHEMA {
        return Err(format!(
            "not a ledger lease (schema {:?}, want {LEASE_SCHEMA:?})",
            entry.schema
        ));
    }
    let stem = path.file_stem().and_then(|s| s.to_str());
    let Some(lease_id) = entry
        .lease_id
        .clone()
        .filter(|id| Some(id.as_str()) == stem)
    else {
        return Err("the file's lease id does not match its name".into());
    };
    let node: Option<u32> = marker.node.as_deref().and_then(|n| n.trim().parse().ok());
    if marker.job.as_deref() != Some(entry.job_id.as_str()) || node != Some(entry.node_idx) {
        return Err(format!(
            "the lease is node {} of job {}, not {PARENT_NODE_ENV}={} of {PARENT_JOB_ENV}={}",
            entry.node_idx,
            entry.job_id,
            marker.node.as_deref().unwrap_or("(unset)"),
            marker.job.as_deref().unwrap_or("(unset)"),
        ));
    }
    if !entry.of_this_boot(boot) {
        return Err(format!(
            "the lease is from an earlier boot ({})",
            entry.boot_id.as_deref().unwrap_or("unknown")
        ));
    }
    if !alive(path, &entry) {
        return Err("the lease is dead: its lock is free and no unit of its node runs".into());
    }
    Ok((
        LeaseParentRef::new(lease_id, entry.job_id, entry.node_idx),
        entry.class,
    ))
}

#[cfg(all(test, unix))]
mod tests {
    use std::sync::Arc;

    use blut_types::admission::QueueClass;

    use super::*;
    use crate::broker::host_admission::{AdmissionQuery, HostAdmission, HostLease, HostVerdict};

    const BROKER: &str = "[queue]\ncapacity = { cpu = 4, ram = \"4G\", gpu = 0 }\n\
        [queue.slices]\nci = \"ci.slice\"\n\
        [pools.heavy]\nslots = 8\n";

    /// Points the admission dir, the broker config, the jobs dir and the
    /// boot id at a temp dir while held.
    struct Sandbox {
        dir: tempfile::TempDir,
        saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl Sandbox {
        fn new() -> Self {
            let lock = crate::TEST_ENV_LOCK
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(dir.path().join("broker.toml"), BROKER).unwrap();
            let mut sandbox = Self {
                dir,
                saved: Vec::new(),
                _lock: lock,
            };
            let root = sandbox.path().to_path_buf();
            sandbox.set("BLUT_ADMISSION_DIR", root.join("admission"));
            sandbox.set("BLUT_BROKER_CONFIG", root.join("broker.toml"));
            sandbox.set("LAMU_TRAIN_JOBS_DIR", root.join("jobs"));
            sandbox.set("BLUT_BOOT_ID", "boot-1".into());
            sandbox.set("BLUT_SYSTEMCTL", root.join("no-systemctl"));
            sandbox
        }

        fn path(&self) -> &Path {
            self.dir.path()
        }

        fn leases(&self) -> PathBuf {
            self.path().join("admission").join(LEASES)
        }

        fn set(&mut self, key: &'static str, value: PathBuf) {
            self.saved.push((key, std::env::var_os(key)));
            // SAFETY: TEST_ENV_LOCK serializes env mutation; restored on drop.
            unsafe { std::env::set_var(key, value) };
        }

        fn ledger(&self) -> Arc<dyn HostAdmission> {
            let cfg = crate::config::broker::load().unwrap();
            crate::broker::ledger::admission(&cfg).unwrap()
        }

        /// The lease file of `job`'s node `node`.
        fn lease_file(&self, job: &str, node: u32) -> PathBuf {
            read_entries(&self.leases())
                .into_iter()
                .find(|(_, e)| e.job_id == job && e.node_idx == node)
                .map(|(p, _)| p)
                .unwrap_or_else(|| panic!("no lease of {job}/{node}"))
        }
    }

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

    fn query(job: &str, node: u32, needs: &str, class: QueueClass) -> AdmissionQuery {
        AdmissionQuery::new(job, node, "toy")
            .with_needs(needs.parse().unwrap())
            .with_class(class)
    }

    fn admit(ledger: &Arc<dyn HostAdmission>, q: &AdmissionQuery) -> HostLease {
        ledger.enqueue(q);
        match ledger.try_admit(q, &[]) {
            HostVerdict::Admit(lease) => lease,
            other => panic!("{}/{} not admitted: {other:?}", q.job_id, q.node_idx),
        }
    }

    fn marker(lease: &Path, job: &str, node: &str) -> Marker {
        Marker {
            lease: lease.to_str().unwrap().to_string(),
            job: Some(job.to_string()),
            node: Some(node.to_string()),
        }
    }

    #[test]
    fn child_env_names_the_live_lease_of_the_node() {
        let sb = Sandbox::new();
        assert!(child_env("p", 2).is_empty(), "no ledger, no marker");
        let ledger = sb.ledger();
        let lease = admit(&ledger, &query("p", 2, "cpu=1", QueueClass::Ci));
        let file = sb.lease_file("p", 2);
        assert_eq!(
            child_env("p", 2),
            [
                (PARENT_LEASE_ENV.into(), file.to_str().unwrap().to_string()),
                (PARENT_JOB_ENV.into(), "p".into()),
                (PARENT_NODE_ENV.into(), "2".into()),
            ]
        );
        assert!(child_env("p", 1).is_empty(), "another node");
        assert!(child_env("q", 2).is_empty(), "another job");
        drop(lease);
        assert!(child_env("p", 2).is_empty(), "the lease ended");
    }

    #[test]
    fn child_env_skips_dead_leases_and_leases_of_an_earlier_boot() {
        let mut sb = Sandbox::new();
        let ledger = sb.ledger();
        let lease = admit(&ledger, &query("p", 0, "cpu=1", QueueClass::Batch));
        let file = sb.lease_file("p", 0);
        let text = std::fs::read_to_string(&file).unwrap();
        drop(lease);
        // The file of a lease whose holder died: no lock is held.
        std::fs::write(&file, &text).unwrap();
        assert!(child_env("p", 0).is_empty(), "a dead lease");

        let lease = admit(&ledger, &query("e", 0, "cpu=1", QueueClass::Batch));
        assert_eq!(child_env("e", 0).len(), 3);
        sb.set("BLUT_BOOT_ID", "boot-2".into());
        assert!(child_env("e", 0).is_empty(), "a lease of an earlier boot");
        drop(lease);
    }

    #[test]
    fn a_marker_of_a_live_lease_of_this_boot_names_the_parent() {
        let sb = Sandbox::new();
        let ledger = sb.ledger();
        let _lease = admit(&ledger, &query("p", 2, "cpu=1", QueueClass::Ci));
        let file = sb.lease_file("p", 2);
        let env = child_env("p", 2);
        let marker = Marker {
            lease: env[0].1.clone(),
            job: Some(env[1].1.clone()),
            node: Some(env[2].1.clone()),
        };
        let parent = check(&marker).unwrap();
        let id = file.file_stem().unwrap().to_str().unwrap();
        assert_eq!(parent.parent, LeaseParentRef::new(id, "p", 2));
        assert_eq!(parent.class, QueueClass::Ci);
        assert_eq!(
            parent.slice.as_deref(),
            Some("ci.slice"),
            "the class's slice"
        );
    }

    #[test]
    fn stale_and_forged_markers_are_refused_with_a_reason() {
        let sb = Sandbox::new();
        let ledger = sb.ledger();
        let _lease = admit(&ledger, &query("p", 2, "cpu=1", QueueClass::Ci));
        let file = sb.lease_file("p", 2);
        let leases = sb.leases();
        let refused = |m: &Marker, boot: &str| validate(m, &leases, Some(boot)).unwrap_err();
        assert!(validate(&marker(&file, "p", "2"), &leases, Some("boot-1")).is_ok());

        let why = refused(&marker(&file, "q", "2"), "boot-1");
        assert!(
            why.contains("not BLUT_PARENT_NODE=2 of BLUT_PARENT_JOB=q"),
            "{why}"
        );
        let why = refused(&marker(&file, "p", "1"), "boot-1");
        assert!(why.contains("node 2 of job p"), "{why}");
        let unset = Marker {
            job: None,
            node: None,
            ..marker(&file, "p", "2")
        };
        assert!(refused(&unset, "boot-1").contains("(unset)"));

        let why = refused(&marker(&file, "p", "2"), "boot-2");
        assert!(why.contains("earlier boot (boot-1)"), "{why}");

        // A copy outside the ledger.
        let forged = sb.path().join("forged");
        std::fs::create_dir_all(&forged).unwrap();
        let copy = forged.join(file.file_name().unwrap());
        std::fs::copy(&file, &copy).unwrap();
        let why = refused(&marker(&copy, "p", "2"), "boot-1");
        assert!(
            why.contains("not a lease file of this host's ledger"),
            "{why}"
        );
        let relative = Marker {
            lease: "leases/x.json".into(),
            ..marker(&file, "p", "2")
        };
        assert!(refused(&relative, "boot-1").contains("absolute"));

        // A lease file under another name: its id no longer matches.
        let renamed = leases.join("renamed.json");
        std::fs::copy(&file, &renamed).unwrap();
        let why = refused(&marker(&renamed, "p", "2"), "boot-1");
        assert!(why.contains("does not match"), "{why}");
        std::fs::remove_file(&renamed).unwrap();

        // A ticket is not a lease.
        let ticket = leases.join("t.json");
        let text = std::fs::read_to_string(&file)
            .unwrap()
            .replace(LEASE_SCHEMA, "blut.ledger.ticket/v1");
        std::fs::write(&ticket, text).unwrap();
        let why = refused(&marker(&ticket, "p", "2"), "boot-1");
        assert!(why.contains("not a ledger lease"), "{why}");
        std::fs::remove_file(&ticket).unwrap();

        let gone = leases.join("gone.json");
        assert!(refused(&marker(&gone, "p", "2"), "boot-1").contains("ended"));
    }

    #[test]
    fn a_dead_lease_is_refused() {
        let sb = Sandbox::new();
        let ledger = sb.ledger();
        let lease = admit(&ledger, &query("p", 0, "cpu=1", QueueClass::Ci));
        let file = sb.lease_file("p", 0);
        let text = std::fs::read_to_string(&file).unwrap();
        drop(lease);
        std::fs::write(&file, text).unwrap();
        let why = validate(&marker(&file, "p", "0"), &sb.leases(), Some("boot-1")).unwrap_err();
        assert!(why.contains("dead"), "{why}");
    }

    #[test]
    fn children_are_the_live_nested_entries_under_the_job() {
        let mut sb = Sandbox::new();
        let ledger = sb.ledger();
        let parent = admit(&ledger, &query("p", 0, "cpu=1", QueueClass::Ci));
        let file = sb.lease_file("p", 0);
        let parent_ref = LeaseParentRef::new(file.file_stem().unwrap().to_str().unwrap(), "p", 0);
        let nested = |job: &str, node: u32| {
            query(job, node, "pool=heavy:1", QueueClass::Ci).with_parent(Some(parent_ref.clone()))
        };
        assert!(children_of("p").is_empty());

        let c1 = admit(&ledger, &nested("c1", 0));
        // A waiting ticket: filed, not admitted.
        let waiting = sb.ledger();
        waiting.enqueue(&nested("c2", 0));
        // A second node of c1, and a node of p naming p (never its own
        // child).
        let _c1_node1 = admit(&ledger, &nested("c1", 1));
        let _p_node1 = admit(&ledger, &nested("p", 1));
        // Under another job, and top-level.
        let _other = admit(
            &ledger,
            &query("x", 0, "pool=heavy:1", QueueClass::Ci)
                .with_parent(Some(LeaseParentRef::new("l", "q", 0))),
        );
        let _top = admit(&ledger, &query("t", 0, "cpu=1", QueueClass::Batch));
        assert_eq!(children_of("p"), ["c1", "c2"]);
        assert_eq!(children_of("q"), ["x"]);
        assert!(children_of("t").is_empty());

        drop(c1);
        drop(waiting);
        assert_eq!(children_of("p"), ["c1"], "c1's node 1 is still leased");

        sb.set("BLUT_BOOT_ID", "boot-2".into());
        assert!(children_of("p").is_empty(), "entries of an earlier boot");
        drop(parent);
    }
}
