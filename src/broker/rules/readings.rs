// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Where rule readings come from: [`Readings`], the live host readings with
//! their host-wide cache, fixed readings from a file, and the recorder the
//! report uses.

use super::command::read_command;
use super::eval::unix_ms;
use super::{CPU_COUNT_KEY, Metric, Reading, poll_interval};
use crate::error::{Result, TrainError};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

/// A source of readings.
pub trait Readings: Send + Sync {
    /// The current value of `metric`.
    fn read(&self, metric: &Metric) -> Reading;

    /// The CPU count, which `per_core` limits multiply by.
    fn cpu_count(&self) -> Reading;
}

/// `load / cpus` from two readings.
fn per_core(load: Reading, cpus: Reading) -> Reading {
    match (load, cpus) {
        (Reading::Value(load), Reading::Value(cpus)) if cpus > 0.0 => Reading::Value(load / cpus),
        (Reading::Value(_), Reading::Value(cpus)) => {
            Reading::error(format!("cpu count {cpus} is not positive"))
        }
        (Reading::Value(_), other) | (other, _) => other,
    }
}

/// Readings taken from the host, each reused for a time to live, so that a
/// waiting node's poll does not run nvidia-smi or a site command every time.
///
/// [`LiveReadings::shared`] also shares them between processes through
/// `<admission_state_dir>/readings.json`: a stale reading is refreshed by the
/// one process that takes `readings.lock` (a try-lock; the others wait for
/// its result), so N waiting processes run each probe once per interval.
/// A corrupt or stale file is probed again. Readings taken through a test
/// seam ([`crate::broker::probe::seams`]) go to `readings.seam.json` instead, never
/// to `readings.json`.
#[derive(Debug)]
pub struct LiveReadings {
    ttl: Duration,
    seams: Option<crate::broker::probe::Seams>,
    shared: Option<SharedCache>,
    memo: Mutex<Memo>,
}

/// The in-process half of [`LiveReadings`].
#[derive(Debug, Default)]
struct Memo {
    readings: HashMap<String, (Instant, Reading)>,
    /// When the Display session was first seen locked, without a shared
    /// cache.
    locked_since_ms: Option<u64>,
}

/// What a probe keeps from one poll to the next.
#[derive(Debug, Default)]
pub(super) struct ProbeState {
    /// When the Display session was first seen locked.
    locked_since_ms: Option<u64>,
}

/// How long a reader waits for another process's refresh of a cheap reading
/// before it probes on its own.
const QUICK_PROBE_BOUND: Duration = Duration::from_secs(2);
/// The same for the GPU readings (nvidia-smi may take 20 s).
const GPU_PROBE_BOUND: Duration = Duration::from_secs(22);
/// The same for the logind readings (one `loginctl` call per session).
const LOGIND_PROBE_BOUND: Duration = Duration::from_secs(20);

impl LiveReadings {
    /// Live readings for this process only, each reused for `ttl` (zero
    /// reads every time). Test seams are honoured as [`crate::broker::probe::seams`]
    /// says.
    pub fn new(ttl: Duration) -> Self {
        Self {
            ttl,
            seams: crate::broker::probe::seams(),
            shared: None,
            memo: Mutex::new(Memo::default()),
        }
    }

    /// Live readings shared host-wide through the admission state
    /// directory's `readings.json`, each reused for the [`poll_interval`].
    /// Without an admission state directory they are this process's only.
    pub fn shared() -> Self {
        let seams = crate::broker::probe::seams();
        let shared = crate::paths::locate_admission_state_dir()
            .ok()
            .map(|dir| SharedCache::new(&dir, seams.clone()));
        Self {
            ttl: poll_interval(),
            seams,
            shared,
            memo: Mutex::new(Memo::default()),
        }
    }

    /// The file readings are shared through, if any.
    pub fn cache_file(&self) -> Option<&Path> {
        self.shared.as_ref().map(|shared| shared.file.as_path())
    }

    /// The test seams these readings honour.
    pub fn seams(&self) -> Option<&crate::broker::probe::Seams> {
        self.seams.as_ref()
    }

    /// The reading for `key`: from this process's memo, else from the shared
    /// file (`bound` is how long to wait for another process's refresh;
    /// `None` keeps the reading in this process), else from `probe`, which
    /// returns every reading it took. The memo stays locked while reading,
    /// so concurrent polls in one process share one probe.
    fn cached(
        &self,
        key: &str,
        bound: Option<Duration>,
        probe: impl FnOnce(&mut ProbeState, u64) -> Vec<(String, Reading)>,
    ) -> Reading {
        let mut memo = self.memo.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((at, reading)) = memo.readings.get(key)
            && at.elapsed() < self.ttl
        {
            return reading.clone();
        }
        let taken = match (&self.shared, bound) {
            (Some(shared), Some(bound)) if !self.ttl.is_zero() => {
                shared.read_through(key, self.ttl, bound, probe)
            }
            _ => {
                let mut state = ProbeState {
                    locked_since_ms: memo.locked_since_ms,
                };
                let taken = probe(&mut state, now_ms());
                memo.locked_since_ms = state.locked_since_ms;
                taken
            }
        };
        let at = Instant::now();
        let mut found = None;
        for (taken_key, reading) in taken {
            if taken_key == key {
                found = Some(reading.clone());
            }
            memo.readings.insert(taken_key, (at, reading));
        }
        found.unwrap_or_else(|| Reading::error(format!("no `{key}` reading was taken")))
    }

    /// [`cached`](Self::cached) of one reading.
    fn single(
        &self,
        key: String,
        bound: Option<Duration>,
        read: impl FnOnce() -> Reading,
    ) -> Reading {
        let probe_key = key.clone();
        self.cached(&key, bound, move |_, _| vec![(probe_key, read())])
    }
}

impl Readings for LiveReadings {
    fn read(&self, metric: &Metric) -> Reading {
        use crate::broker::probe;
        let key = metric.key();
        let quick = Some(QUICK_PROBE_BOUND);
        match metric {
            Metric::RamAvailableGib => self.single(key, quick, probe::mem_available_gib),
            Metric::Load1 => self.single(key, quick, probe::load1),
            Metric::Load1PerCore => per_core(self.read(&Metric::Load1), self.cpu_count()),
            Metric::DiskFreeGib { path } => self.single(key, quick, || probe::disk_free_gib(path)),
            Metric::GpuLargestProcMib => self.single(
                key,
                Some(GPU_PROBE_BOUND),
                crate::broker::gpu::largest_compute_app_mib,
            ),
            Metric::GpuUsedMib => {
                self.single(key, Some(GPU_PROBE_BOUND), crate::broker::gpu::gpu_used_mib)
            }
            Metric::Command { argv, timeout_secs } => {
                let timeout = Duration::from_secs(*timeout_secs);
                self.single(key, Some(timeout + QUICK_PROBE_BOUND), || {
                    read_command(argv, timeout)
                })
            }
            Metric::GamemodeClients => {
                let seams = self.seams.as_ref();
                self.single(key, quick, || crate::broker::probe::gamemode_clients(seams))
            }
            Metric::FullscreenWindow => {
                let seams = self.seams.as_ref();
                self.single(key, quick, || {
                    crate::broker::probe::fullscreen_window(seams)
                })
            }
            Metric::ProcessCount { names } => {
                let seams = self.seams.as_ref();
                self.single(key, quick, || {
                    crate::broker::probe::process_count(names, seams)
                })
            }
            Metric::GpuForeignMib { ignore } => {
                let seams = self.seams.as_ref();
                self.single(key, Some(GPU_PROBE_BOUND), || {
                    crate::broker::gpu::gpu_foreign_mib(ignore, seams)
                })
            }
            Metric::SessionIdleSecs
            | Metric::SessionLockedSecs
            | Metric::RemoteSessions
            | Metric::RemoteSessionIdleSecs => {
                let seams = self.seams.as_ref();
                self.cached(&key, Some(LOGIND_PROBE_BOUND), |state, now_ms| {
                    logind_readings(seams, state, now_ms)
                })
            }
            Metric::Psi {
                cgroup,
                resource,
                kind,
                window,
            } => {
                let seams = self.seams.as_ref();
                self.single(key, quick, || {
                    probe::psi(cgroup, *resource, *kind, *window, seams)
                })
            }
        }
    }

    fn cpu_count(&self) -> Reading {
        // The CPUs this process may use: never shared between processes.
        self.single(
            CPU_COUNT_KEY.to_string(),
            None,
            crate::broker::probe::cpu_count,
        )
    }
}

/// The four logind readings from one round of `loginctl` calls. The lock
/// is timed from the first poll that saw it (`state`); an unlock or a
/// missing Display session resets that, a failed call does not.
fn logind_readings(
    seams: Option<&crate::broker::probe::Seams>,
    state: &mut ProbeState,
    now_ms: u64,
) -> Vec<(String, Reading)> {
    let found = crate::broker::probe::logind(seams, now_ms);
    vec![
        (Metric::SessionIdleSecs.key(), found.idle_secs),
        (
            Metric::SessionLockedSecs.key(),
            time_lock(found.locked, state, now_ms),
        ),
        (Metric::RemoteSessions.key(), found.remote_sessions),
        (Metric::RemoteSessionIdleSecs.key(), found.remote_idle_secs),
    ]
}

/// Seconds locked, from whether the Display session is locked now and when
/// a poll first saw it locked (`state`, updated).
pub(super) fn time_lock(
    locked: std::result::Result<bool, Reading>,
    state: &mut ProbeState,
    now_ms: u64,
) -> Reading {
    match locked {
        Ok(true) => {
            let since = *state.locked_since_ms.get_or_insert(now_ms);
            Reading::Value(now_ms.saturating_sub(since) as f64 / 1000.0)
        }
        Ok(false) => {
            state.locked_since_ms = None;
            Reading::Value(0.0)
        }
        Err(Reading::Missing(why)) => {
            state.locked_since_ms = None;
            Reading::Missing(why)
        }
        Err(other) => other,
    }
}

/// The wall clock, in ms since the epoch (0 if it is before 1970).
fn now_ms() -> u64 {
    unix_ms().unwrap_or(0)
}

// ── the host-wide readings cache ───────────────────────────────────────

/// The version of the readings cache document.
const CACHE_VERSION: u32 = 1;

/// A cached reading older than this is dropped when the file is rewritten.
const CACHE_KEEP_MS: u64 = 24 * 60 * 60 * 1000;

/// `readings.json` (or, under test seams, `readings.seam.json`) and its
/// lock file.
#[derive(Debug)]
pub(super) struct SharedCache {
    pub(super) file: PathBuf,
    lock: PathBuf,
    seams: Option<crate::broker::probe::Seams>,
}

/// The cache file's document.
#[derive(Debug, Default, Serialize, Deserialize)]
pub(super) struct CacheDoc {
    #[serde(default)]
    version: u32,
    /// The seams its readings were taken through (only in
    /// `readings.seam.json`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    seams: Option<crate::broker::probe::Seams>,
    #[serde(default)]
    readings: BTreeMap<String, CachedReading>,
    /// When the Display session was first seen locked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    locked_since_ms: Option<u64>,
}

/// One reading and when it was taken.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedReading {
    at_ms: u64,
    /// The readings-file form: a number, `{"missing": why}` or
    /// `{"error": why}`.
    reading: serde_json::Value,
}

impl SharedCache {
    pub(super) fn new(dir: &Path, seams: Option<crate::broker::probe::Seams>) -> Self {
        let stem = if seams.is_some() {
            "readings.seam"
        } else {
            "readings"
        };
        Self {
            file: dir.join(format!("{stem}.json")),
            lock: dir.join(format!("{stem}.lock")),
            seams,
        }
    }

    /// The document, when the file holds a readable one taken through the
    /// same seams. A missing, corrupt or foreign file is `None`.
    pub(super) fn load(&self) -> Option<CacheDoc> {
        let bytes = std::fs::read(&self.file).ok()?;
        let doc: CacheDoc = serde_json::from_slice(&bytes).ok()?;
        (doc.version == CACHE_VERSION && doc.seams == self.seams).then_some(doc)
    }

    /// `key`'s reading in `doc` when it is younger than `ttl`. One stamped in
    /// the future (the clock went back) is stale.
    fn fresh(doc: &CacheDoc, key: &str, now_ms: u64, ttl: Duration) -> Option<Reading> {
        let entry = doc.readings.get(key)?;
        let age = now_ms.checked_sub(entry.at_ms)?;
        if u128::from(age) >= ttl.as_millis() {
            return None;
        }
        reading_from_json(&entry.reading)
    }

    /// `key` from the file when fresh, else from `probe` under the lock,
    /// written back for the other processes. While another process holds
    /// the lock this waits up to `bound` for its result, then probes on its
    /// own without writing.
    pub(super) fn read_through(
        &self,
        key: &str,
        ttl: Duration,
        bound: Duration,
        probe: impl FnOnce(&mut ProbeState, u64) -> Vec<(String, Reading)>,
    ) -> Vec<(String, Reading)> {
        let fresh_now = || {
            self.load()
                .and_then(|doc| Self::fresh(&doc, key, now_ms(), ttl))
                .map(|reading| vec![(key.to_string(), reading)])
        };
        if let Some(found) = fresh_now() {
            return found;
        }
        let deadline = Instant::now() + bound;
        let mut step = Duration::from_millis(5);
        loop {
            match self.try_lock() {
                Ok(Some(_guard)) => {
                    let mut doc = self.load().unwrap_or_default();
                    let now = now_ms();
                    if let Some(reading) = Self::fresh(&doc, key, now, ttl) {
                        return vec![(key.to_string(), reading)];
                    }
                    let mut state = ProbeState {
                        locked_since_ms: doc.locked_since_ms,
                    };
                    let taken = probe(&mut state, now);
                    doc.version = CACHE_VERSION;
                    doc.seams = self.seams.clone();
                    doc.locked_since_ms = state.locked_since_ms;
                    doc.readings
                        .retain(|_, entry| now.saturating_sub(entry.at_ms) < CACHE_KEEP_MS);
                    for (taken_key, reading) in &taken {
                        let reading = serde_json::to_value(reading).unwrap_or_default();
                        doc.readings.insert(
                            taken_key.clone(),
                            CachedReading {
                                at_ms: now,
                                reading,
                            },
                        );
                    }
                    if let Err(e) = self.write(&doc) {
                        tracing::debug!("readings cache {}: {e}", self.file.display());
                    }
                    return taken;
                }
                Ok(None) if Instant::now() < deadline => {
                    std::thread::sleep(step);
                    step = (step * 2).min(Duration::from_millis(50));
                    if let Some(found) = fresh_now() {
                        return found;
                    }
                }
                Ok(None) | Err(_) => break,
            }
        }
        let mut state = ProbeState {
            locked_since_ms: self.load().and_then(|doc| doc.locked_since_ms),
        };
        probe(&mut state, now_ms())
    }

    /// Take the cache lock if it is free right now.
    pub(super) fn try_lock(&self) -> std::io::Result<Option<crate::fslock::Guard>> {
        if let Some(dir) = self.lock.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&self.lock)?;
        crate::fslock::try_lock_exclusive(file)
    }

    /// Replace the file atomically (the caller holds the lock).
    fn write(&self, doc: &CacheDoc) -> std::io::Result<()> {
        let body = serde_json::to_vec_pretty(doc).map_err(std::io::Error::other)?;
        let name = self
            .file
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let tmp = self
            .file
            .with_file_name(format!(".{name}.{}.tmp", std::process::id()));
        std::fs::write(&tmp, body)?;
        std::fs::rename(&tmp, &self.file).inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })
    }
}

/// Readings from a JSON object of reading key ([`Metric::key`], or
/// [`CPU_COUNT_KEY`]) to a number, `{"missing": why}` or `{"error": why}`. A
/// key the object lacks reads as missing, except that `load1_per_core` is
/// derived from `load1` and `cpu_count` when absent.
#[derive(Debug, Clone, Default)]
pub struct FixedReadings {
    pub(super) values: BTreeMap<String, Reading>,
}

impl FixedReadings {
    /// Readings from a map of key to reading.
    pub fn new(values: BTreeMap<String, Reading>) -> Self {
        Self { values }
    }

    /// Parse the JSON form.
    pub fn from_json(text: &str) -> Result<Self> {
        let object: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(text).map_err(|e| TrainError::other(format!("readings: {e}")))?;
        let mut values = BTreeMap::new();
        for (key, value) in object {
            let reading = reading_from_json(&value).ok_or_else(|| {
                TrainError::other(format!(
                    "readings: `{key}` must be a number, {{\"missing\": why}} or {{\"error\": why}}"
                ))
            })?;
            values.insert(key, reading);
        }
        Ok(Self { values })
    }

    /// Read and parse a readings file.
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|source| TrainError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_json(&text).map_err(|e| TrainError::other(format!("{}: {e}", path.display())))
    }

    fn get(&self, key: &str) -> Option<Reading> {
        self.values.get(key).cloned()
    }
}

fn reading_from_json(value: &serde_json::Value) -> Option<Reading> {
    if let Some(v) = value.as_f64() {
        return Some(Reading::Value(v));
    }
    let object = value.as_object()?;
    if object.len() != 1 {
        return None;
    }
    let (kind, why) = object.iter().next()?;
    let why = why.as_str()?.to_string();
    match kind.as_str() {
        "missing" => Some(Reading::Missing(why)),
        "error" => Some(Reading::Error(why)),
        _ => None,
    }
}

impl Readings for FixedReadings {
    fn read(&self, metric: &Metric) -> Reading {
        let key = metric.key();
        if let Some(reading) = self.get(&key) {
            return reading;
        }
        match metric {
            Metric::Load1PerCore => per_core(self.read(&Metric::Load1), self.cpu_count()),
            _ => Reading::missing(format!("no `{key}` in the readings")),
        }
    }

    fn cpu_count(&self) -> Reading {
        self.get(CPU_COUNT_KEY)
            .unwrap_or_else(|| Reading::missing(format!("no `{CPU_COUNT_KEY}` in the readings")))
    }
}

/// Every reading fails with the same message (an unreadable readings file).
pub(super) struct Unreadable(pub(super) String);

impl Readings for Unreadable {
    fn read(&self, _: &Metric) -> Reading {
        Reading::error(self.0.clone())
    }

    fn cpu_count(&self) -> Reading {
        Reading::error(self.0.clone())
    }
}

/// Remembers every reading it passes on, for the report.
pub(super) struct Recorder<'a> {
    pub(super) inner: &'a dyn Readings,
    pub(super) seen: Mutex<BTreeMap<String, Reading>>,
}

impl Recorder<'_> {
    fn note(&self, key: String, reading: &Reading) {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(key, reading.clone());
    }
}

impl Readings for Recorder<'_> {
    fn read(&self, metric: &Metric) -> Reading {
        let reading = self.inner.read(metric);
        self.note(metric.key(), &reading);
        reading
    }

    fn cpu_count(&self) -> Reading {
        let reading = self.inner.cpu_count();
        self.note(CPU_COUNT_KEY.to_string(), &reading);
        reading
    }
}
