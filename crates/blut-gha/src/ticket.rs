// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Live mode, the poller's half (S4-gha-live): reconcile's actions for the
//! repositories with `mode = "live"`, carried out.
//!
//! - **FileTicket** writes `<state>/tickets/<id>.toml` (mode 0600, no
//!   secrets) and starts its driver as a transient user unit in ci.slice:
//!   `systemd-run --user --collect --slice=ci.slice --unit=<id> -- blut run
//!   --class ci --pool <pool> --wait 23h --project <project> --supersede <key>
//!   --supersede-ref refs/heads/<branch> --generation <run_number> <id>.toml`.
//!   The ticket id is also the PlanSpec's name (the file's stem), which is how
//!   a later tick finds the ticket's blut job directory.
//! - **CancelTicket** is `blut cancel <job>` of the ticket's blut job, or
//!   `systemctl --user stop <id>.service` before the job directory exists.
//! - **CancelRun** and **Reap** need GitHub; [`LiveApi`] mints the narrow
//!   token each needs (`actions:write`, `administration:write`) once a tick.
//!
//! Each tick first reads where every live ticket is ([`refresh`]): waiting,
//! admitted (starting or busy), or ended, and how it ended:
//! - `done`: its runner ran;
//! - `failed` (exit 75 when no jitconfig came or the wait ran out, or any
//!   other failure): re-ticketed unless the job has been queued 23 h;
//! - `cancelled` with `cancel_origin.json`: a person or a supersede, never
//!   re-ticketed;
//! - `cancelled` without one, a job dir left live by an earlier boot, a
//!   driver whose process is gone, or a ticket whose job dir never appeared:
//!   a signal, a reboot or a crash. Re-ticketed, and the run is never
//!   cancelled.
//!
//! An admitted runner (`blut-gha runner`) holds no credential. It writes
//! `$XDG_RUNTIME_DIR/blut-gha/<id>/admitted.json` and starts the poll unit;
//! [`serve_markers`] then mints the jitconfig with an `administration:write`
//! token and writes it beside the marker with mode 0600.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::Command;

use blut_types::sched::{CANCEL_ORIGIN_FILE, CancelOrigin};
use serde::{Deserialize, Serialize};

use crate::Log;
use crate::auth::{self, Purpose, Secret};
use crate::config::{GhaConfig, Mode, RepoConfig};
use crate::github::{ApiError, ErrorKind, Forge, GitHub, InstallationToken, Jit, JitRequest};
use crate::reconcile::{Action, EndedTicket, RunnerObs, TicketEnd, TicketObs, TicketState};
use crate::state::{self, RepoState};

/// The live ledger's file name, beside the snapshot.
pub const LIVE_FILE: &str = "live.json";
/// The live ledger's schema name.
pub const LIVE_SCHEMA: &str = "blut-gha.live/v1";
/// Ticket files, under the state directory.
pub const TICKETS_DIR: &str = "tickets";
/// Under `$XDG_RUNTIME_DIR`: one directory per admitted ticket.
pub const RUNTIME_SUBDIR: &str = "blut-gha";
/// The runner's admission marker.
pub const ADMITTED_FILE: &str = "admitted.json";
/// The jitconfig the poller writes for the runner (mode 0600).
pub const JITCONFIG_FILE: &str = "jitconfig";
/// Written once the jitconfig was minted, so it is minted once.
pub const SERVED_FILE: &str = "served";
/// The poll oneshot the runner starts.
pub const POLL_UNIT: &str = "blut-gha-poll.service";
/// The slice every driver runs in.
pub const CI_SLICE: &str = "ci.slice";
/// How long a ticket waits for admission: GitHub fails a job queued 24 h.
pub const TICKET_WAIT: &str = "23h";
/// The work folder of every runner, relative to its agent.
pub const WORK_FOLDER: &str = "_work";
/// The default runner group.
pub const RUNNER_GROUP_ID: u64 = 1;
/// A ticket whose job directory has not appeared this long after it was
/// filed is lost (its driver never started).
pub const LOST_AFTER_SECS: u64 = 300;
/// Runners are listed for the reaper at most this often, unless a ticket
/// with a runner ended.
pub const REAP_INTERVAL_SECS: u64 = 600;
/// A runner that ended this soon after admission without running failed fast.
pub const FAST_FAIL_SECS: u64 = 60;
/// This many fast failures in a row hold the repository's filing ...
pub const FAST_FAIL_LIMIT: u32 = 5;
/// ... for this long (supervise.sh's throttle, by ticks instead of loops).
pub const FAST_FAIL_HOLD_SECS: u64 = 600;

/// What blut-gha remembers about its live tickets between ticks, beyond the
/// snapshot's [`TicketObs`]. No credential: none of its types has a field
/// for one.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveState {
    /// [`LIVE_SCHEMA`].
    pub schema: String,
    /// By ticket id.
    #[serde(default)]
    pub tickets: BTreeMap<String, LiveTicket>,
    /// By `owner/repo`.
    #[serde(default)]
    pub repos: BTreeMap<String, LiveRepo>,
}

impl Default for LiveState {
    fn default() -> Self {
        Self {
            schema: LIVE_SCHEMA.into(),
            tickets: BTreeMap::new(),
            repos: BTreeMap::new(),
        }
    }
}

/// One live ticket.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveTicket {
    /// `owner/repo`.
    pub repo: String,
    /// Its blut job, once found.
    #[serde(default)]
    pub blut_job: Option<String>,
    /// When its runner wrote the admission marker, Unix seconds.
    #[serde(default)]
    pub admitted_at: Option<u64>,
}

/// One live repository.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveRepo {
    /// When its runners were last listed for the reaper.
    #[serde(default)]
    pub last_reap_at: Option<u64>,
    /// A ticket with a runner ended since: list them on the next tick.
    #[serde(default)]
    pub reap_due: bool,
    /// Fast failures in a row.
    #[serde(default)]
    pub fast_failures: u32,
    /// No ticket is filed before this, Unix seconds.
    #[serde(default)]
    pub hold_until: Option<u64>,
}

impl LiveState {
    /// Read `<dir>/live.json`; a missing or unreadable one starts empty.
    pub fn load(dir: &Path, log: &mut Log<'_>) -> Self {
        let path = dir.join(LIVE_FILE);
        match std::fs::read(&path) {
            Ok(b) => match serde_json::from_slice::<LiveState>(&b) {
                Ok(s) if s.schema == LIVE_SCHEMA => s,
                _ => {
                    log.line(format!(
                        "{} is unreadable; starting the live ledger empty",
                        path.display()
                    ));
                    Self::default()
                }
            },
            Err(_) => Self::default(),
        }
    }

    /// Write it, mode 0600.
    pub fn save(&self, dir: &Path) -> std::io::Result<()> {
        let mut bytes = serde_json::to_vec_pretty(self)?;
        bytes.push(b'\n');
        state::write_private(&dir.join(LIVE_FILE), &bytes)
    }
}

/// The admission marker a runner writes. No credential.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Admitted {
    /// `owner/repo`.
    pub repo: String,
    /// The ticket id.
    pub ticket: String,
    /// The runner name it registers as (`<prefix>-<slot>`).
    pub runner_name: String,
    /// Its slot.
    pub slot: u32,
    /// Unix seconds.
    pub admitted_at: u64,
}

/// Where live mode reads and writes on this host, and which programs it starts.
#[derive(Debug, Clone)]
pub struct Host {
    /// The state directory (`~/.local/state/blut-gha`).
    pub state_dir: PathBuf,
    /// `$XDG_RUNTIME_DIR/blut-gha`.
    pub runtime_dir: PathBuf,
    /// blut's jobs directory.
    pub jobs_dir: PathBuf,
    /// `$XDG_DATA_HOME`, or `~/.local/share`: the default work roots' parent.
    pub data_home: PathBuf,
    /// This binary, which the ticket's node runs.
    pub self_exe: PathBuf,
    /// This boot's id, when readable.
    pub boot_id: Option<String>,
    /// `systemd-run` (`$BLUT_SYSTEMD_RUN`).
    pub systemd_run: OsString,
    /// `systemctl` (`$BLUT_SYSTEMCTL`).
    pub systemctl: OsString,
    /// `blut`.
    pub blut: OsString,
    /// The child environment: [`crate::CHILD_ENV`] only.
    pub child_env: Vec<(&'static str, OsString)>,
}

fn non_empty(env: crate::Env<'_>, k: &str) -> Option<OsString> {
    env(k).filter(|v| !v.is_empty())
}

impl Host {
    /// From the environment, with state in `state_dir`.
    pub fn from_env(env: crate::Env<'_>, state_dir: &Path) -> Result<Self, String> {
        let home = non_empty(env, "HOME").map(PathBuf::from);
        let runtime = non_empty(env, "XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .ok_or("live mode needs XDG_RUNTIME_DIR (a user session's runtime directory)")?;
        let data_home = non_empty(env, "XDG_DATA_HOME")
            .map(PathBuf::from)
            .or_else(|| home.as_ref().map(|h| h.join(".local").join("share")))
            .ok_or("neither XDG_DATA_HOME nor HOME is set")?;
        // The engine's jobs dir: each `BLUT_*` name, else its pre-0.4
        // `LAMU_*` name.
        let renamed = |name: &str| {
            non_empty(env, name).or_else(|| non_empty(env, &name.replacen("BLUT_", "LAMU_", 1)))
        };
        let jobs_dir = renamed("BLUT_TRAIN_JOBS_DIR")
            .map(PathBuf::from)
            .or_else(|| renamed("BLUT_TRAIN_DATA_DIR").map(|d| PathBuf::from(d).join("train-jobs")))
            .unwrap_or_else(|| {
                // The engine's default, or the pre-0.4 one while only that
                // exists (`blut::paths::store_default`).
                let new = data_home.join("blut").join("train-jobs");
                let legacy = data_home.join("lamu").join("train-jobs");
                let exists = |p: &Path| std::fs::symlink_metadata(p).is_ok();
                if !exists(&new) && exists(&legacy) {
                    legacy
                } else {
                    new
                }
            });
        let self_exe =
            std::env::current_exe().map_err(|e| format!("cannot find this binary's path: {e}"))?;
        Ok(Self {
            state_dir: state_dir.to_path_buf(),
            runtime_dir: runtime.join(RUNTIME_SUBDIR),
            jobs_dir,
            data_home,
            self_exe,
            boot_id: read_boot_id(),
            systemd_run: non_empty(env, "BLUT_SYSTEMD_RUN").unwrap_or_else(|| "systemd-run".into()),
            systemctl: non_empty(env, "BLUT_SYSTEMCTL").unwrap_or_else(|| "systemctl".into()),
            blut: "blut".into(),
            child_env: crate::CHILD_ENV
                .iter()
                .filter_map(|k| env(k).map(|v| (*k, v)))
                .collect(),
        })
    }

    /// A command whose environment holds only [`crate::CHILD_ENV`].
    pub fn command(&self, program: &OsStr) -> Command {
        let env = |k: &str| {
            self.child_env
                .iter()
                .find(|(n, _)| *n == k)
                .map(|(_, v)| v.clone())
        };
        crate::child_command(program, &env)
    }

    fn ticket_path(&self, id: &str) -> PathBuf {
        self.state_dir.join(TICKETS_DIR).join(format!("{id}.toml"))
    }

    /// The runtime directory of ticket `id`.
    pub fn marker_dir(&self, id: &str) -> PathBuf {
        self.runtime_dir.join(id)
    }

    /// Remove a ticket's file and runtime directory.
    fn forget(&self, id: &str) {
        let _ = std::fs::remove_file(self.ticket_path(id));
        let _ = std::fs::remove_dir_all(self.marker_dir(id));
    }
}

fn read_boot_id() -> Option<String> {
    std::fs::read_to_string("/proc/sys/kernel/random/boot_id")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// A string safe as a ticket id, a unit name and a path component.
pub fn safe_id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 200
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        && !s.starts_with('-')
}

/// `blut-gha-<repo>-<job>-<filed_at>`: unique per filing, so a re-ticket of
/// the same job never meets its predecessor's unit or job directory.
pub fn ticket_id(rc: &RepoConfig, job_id: u64, now: u64) -> String {
    let slug: String = rc
        .short_name()
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    format!("blut-gha-{}-{job_id}-{now}", slug.trim_matches('-'))
}

/// `needs` as blut's needs syntax: `ram=16G,cpu=4`.
fn needs_spec(needs: &toml::Table) -> Result<Option<String>, String> {
    let mut parts = Vec::new();
    for (k, v) in needs {
        let v = match v {
            toml::Value::String(s) => s.clone(),
            toml::Value::Integer(i) => i.to_string(),
            toml::Value::Float(f) => f.to_string(),
            toml::Value::Boolean(b) => b.to_string(),
            _ => return Err(format!("needs.{k} must be a string or a number")),
        };
        if k.contains([',', '=']) || v.contains([',', '=']) {
            return Err(format!("needs.{k} = {v:?} cannot hold ',' or '='"));
        }
        parts.push(format!("{k}={v}"));
    }
    Ok((!parts.is_empty()).then(|| parts.join(",")))
}

/// The ticket file: one node running `blut-gha runner`. No secrets.
pub fn ticket_toml(
    rc: &RepoConfig,
    host: &Host,
    id: &str,
    workflow: &str,
    job_name: &str,
) -> Result<String, String> {
    let work_root = rc.work_root_or(&host.data_home);
    let run: Vec<String> = vec![
        host.self_exe.to_string_lossy().into_owned(),
        "runner".into(),
        "--repo".into(),
        rc.name.clone(),
        "--ticket".into(),
        id.into(),
        "--work-root".into(),
        work_root.to_string_lossy().into_owned(),
        "--slots".into(),
        rc.slots.to_string(),
        "--runner-prefix".into(),
        rc.runner_prefix(),
        "--jitconfig-via".into(),
        rc.jitconfig_via.as_str().into(),
        "--max-job-secs".into(),
        rc.max_job_secs.to_string(),
    ];
    let mut node = toml::Table::new();
    node.insert("id".into(), "runner".into());
    node.insert(
        "run".into(),
        toml::Value::Array(run.into_iter().map(toml::Value::String).collect()),
    );
    node.insert(
        "label".into(),
        format!("gha {} {workflow}/{job_name}", rc.name).into(),
    );
    node.insert("effect".into(), "at_most_once".into());
    // The runner's own bound, plus the 90 s config wait and the kill grace.
    node.insert(
        "timeout".into(),
        format!("{}s", rc.max_job_secs + 300).into(),
    );
    if let Some(n) = needs_spec(&rc.needs)? {
        node.insert("needs".into(), n.into());
    }
    if !rc.env.is_empty() {
        let env: toml::Table = rc
            .env
            .iter()
            .map(|(k, v)| (k.clone(), toml::Value::String(v.clone())))
            .collect();
        node.insert("env".into(), toml::Value::Table(env));
    }
    // The runner writes its marker under XDG_RUNTIME_DIR and starts the poll
    // unit through the user bus.
    node.insert(
        "env_pass".into(),
        toml::Value::Array(vec![
            "XDG_RUNTIME_DIR".into(),
            "DBUS_SESSION_BUS_ADDRESS".into(),
        ]),
    );
    let mut doc = toml::Table::new();
    doc.insert("version".into(), 1.into());
    doc.insert(
        "node".into(),
        toml::Value::Array(vec![toml::Value::Table(node)]),
    );
    toml::to_string(&doc).map_err(|e| format!("cannot write the ticket file: {e}"))
}

/// The ticket's driver: `systemd-run ... -- blut run ... <ticket.toml>`.
#[allow(clippy::too_many_arguments)]
pub fn driver_argv(
    rc: &RepoConfig,
    host: &Host,
    id: &str,
    ticket_file: &Path,
    workflow: &str,
    head_branch: Option<&str>,
    run_number: u64,
) -> Vec<OsString> {
    let project = rc.project();
    let ref_name = head_branch.map(|b| format!("refs/heads/{b}"));
    let key = blut_types::sched::supersede_key(&project, workflow, ref_name.as_deref());
    let mut a: Vec<OsString> = vec![
        "--user".into(),
        "--collect".into(),
        format!("--slice={CI_SLICE}").into(),
        format!("--unit={id}").into(),
        "--".into(),
        host.blut.clone(),
        "run".into(),
        "--class".into(),
        "ci".into(),
        "--pool".into(),
        rc.pool_name().into(),
        "--wait".into(),
        TICKET_WAIT.into(),
        "--project".into(),
        project.into(),
        "--supersede".into(),
        key.into(),
    ];
    if let Some(r) = ref_name {
        a.push("--supersede-ref".into());
        a.push(r.into());
    }
    a.push("--generation".into());
    a.push(run_number.to_string().into());
    a.push(ticket_file.as_os_str().to_owned());
    a
}

/// Where a ticket's blut job is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JobLook {
    /// No job directory yet.
    Missing,
    /// Waiting for admission.
    Waiting,
    /// Admitted and live.
    Running,
    /// Ended; when, if the state file says.
    Ended(TicketEnd, Option<u64>),
}

fn mtime(p: &Path) -> Option<u64> {
    std::fs::metadata(p)
        .ok()?
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| d.as_secs())
}

#[derive(Deserialize)]
struct PlanName {
    name: String,
}

#[derive(Deserialize)]
struct LaunchBoot {
    #[serde(default)]
    boot_id: Option<String>,
}

/// Find the blut jobs of `wanted` ticket ids: their PlanSpec carries the id
/// as its name. Only directories changed since `since` are read.
fn scan_jobs(jobs_dir: &Path, wanted: &BTreeSet<String>, since: u64) -> BTreeMap<String, String> {
    let mut found = BTreeMap::new();
    if wanted.is_empty() {
        return found;
    }
    let Ok(read) = std::fs::read_dir(jobs_dir) else {
        return found;
    };
    for e in read.flatten() {
        let Ok(job) = e.file_name().into_string() else {
            continue;
        };
        if job.starts_with('.') || mtime(&e.path()).is_some_and(|m| m + 60 < since) {
            continue;
        }
        let Ok(body) = std::fs::read(e.path().join("planspec.json")) else {
            continue;
        };
        if let Ok(p) = serde_json::from_slice::<PlanName>(&body)
            && wanted.contains(&p.name)
        {
            found.insert(p.name, job);
        }
    }
    found
}

fn process_alive(pid: u32) -> bool {
    Path::new("/proc").join(pid.to_string()).exists()
}

/// Where blut job `job` is.
fn look(host: &Host, job: &str) -> JobLook {
    let dir = host.jobs_dir.join(job);
    let Ok(label) = std::fs::read_to_string(dir.join("state")) else {
        return JobLook::Missing;
    };
    let ended_at = mtime(&dir.join("state"));
    match label.trim() {
        "done" => JobLook::Ended(TicketEnd::Done, ended_at),
        "failed" => JobLook::Ended(TicketEnd::TempFail, ended_at),
        "cancelled" => {
            let origin = match std::fs::read(dir.join(CANCEL_ORIGIN_FILE)) {
                // A record that does not parse was still written by a person
                // or a supersede: signals never write one.
                Ok(b) => Some(
                    serde_json::from_slice::<CancelOrigin>(&b)
                        .unwrap_or_else(|_| CancelOrigin::user("unreadable record")),
                ),
                Err(_) => None,
            };
            JobLook::Ended(TicketEnd::from_cancel_origin(origin.as_ref()), ended_at)
        }
        live => {
            // A live state left by an earlier boot, or by a driver that is
            // gone, is a signal's work.
            let boot = std::fs::read(dir.join("launch.json"))
                .ok()
                .and_then(|b| serde_json::from_slice::<LaunchBoot>(&b).ok())
                .and_then(|l| l.boot_id);
            if let (Some(theirs), Some(ours)) = (boot, host.boot_id.as_deref())
                && theirs != ours
            {
                return JobLook::Ended(TicketEnd::Signal, None);
            }
            if let Some(pid) = std::fs::read_to_string(dir.join("pid"))
                .ok()
                .and_then(|p| p.trim().parse::<u32>().ok())
                && Path::new("/proc/self").exists()
                && !process_alive(pid)
            {
                return JobLook::Ended(TicketEnd::Signal, None);
            }
            if live == "queued" {
                JobLook::Waiting
            } else {
                JobLook::Running
            }
        }
    }
}

fn read_admitted(host: &Host, id: &str) -> Option<Admitted> {
    let b = std::fs::read(host.marker_dir(id).join(ADMITTED_FILE)).ok()?;
    serde_json::from_slice(&b).ok()
}

/// Bring the live tickets of `rc` up to date with their blut jobs: move
/// ended ones to `st.ended`, mark admitted ones starting or busy.
pub fn refresh(
    rc: &RepoConfig,
    st: &mut RepoState,
    live: &mut LiveState,
    host: &Host,
    now: u64,
    log: &mut Log<'_>,
) {
    let unknown: BTreeSet<String> = st
        .tickets
        .iter()
        .filter(|t| live.tickets.get(&t.id).is_none_or(|l| l.blut_job.is_none()))
        .map(|t| t.id.clone())
        .collect();
    let since = st
        .tickets
        .iter()
        .filter(|t| unknown.contains(&t.id))
        .map(|t| t.filed_at)
        .min()
        .unwrap_or(now);
    let found = scan_jobs(&host.jobs_dir, &unknown, since);
    let busy_runners: BTreeSet<String> = st
        .all_jobs()
        .filter(|j| j.status == crate::reconcile::JobStatus::InProgress)
        .filter_map(|j| j.runner_name.clone())
        .collect();
    let lr = live.repos.entry(rc.name.clone()).or_default();
    let mut keep = Vec::new();
    for mut t in std::mem::take(&mut st.tickets) {
        let lt = live
            .tickets
            .entry(t.id.clone())
            .or_insert_with(|| LiveTicket {
                repo: rc.name.clone(),
                ..LiveTicket::default()
            });
        if lt.blut_job.is_none() {
            lt.blut_job = found.get(&t.id).cloned();
        }
        let seen = match &lt.blut_job {
            Some(job) => look(host, job),
            None => JobLook::Missing,
        };
        let end = match seen {
            JobLook::Missing if now.saturating_sub(t.filed_at) >= LOST_AFTER_SECS => {
                log.line(format!(
                    "{}: ticket {} has no blut job {} s after filing; its driver is lost",
                    rc.name, t.id, LOST_AFTER_SECS
                ));
                Some((TicketEnd::Signal, now))
            }
            JobLook::Missing | JobLook::Waiting => {
                t.state = TicketState::Waiting;
                None
            }
            JobLook::Running => {
                if let Some(a) = read_admitted(host, &t.id) {
                    lt.admitted_at.get_or_insert(a.admitted_at);
                    t.runner_name = Some(a.runner_name);
                }
                t.state = if t
                    .runner_name
                    .as_ref()
                    .is_some_and(|n| busy_runners.contains(n))
                {
                    TicketState::Busy
                } else {
                    TicketState::Starting
                };
                None
            }
            JobLook::Ended(end, at) => Some((end, at.unwrap_or(now))),
        };
        let Some((end, ended_at)) = end else {
            keep.push(t);
            continue;
        };
        if t.runner_name.is_none() {
            t.runner_name = read_admitted(host, &t.id).map(|a| a.runner_name);
        }
        if let Some(a) = read_admitted(host, &t.id) {
            lt.admitted_at.get_or_insert(a.admitted_at);
        }
        log.line(format!(
            "{}: ticket {} for job {} ended: {end:?}",
            rc.name, t.id, t.for_job
        ));
        // supervise.sh's throttle: runners failing right after admission.
        let fast = matches!(end, TicketEnd::TempFail | TicketEnd::Signal)
            && lt
                .admitted_at
                .is_some_and(|a| ended_at.saturating_sub(a) < FAST_FAIL_SECS);
        if fast {
            lr.fast_failures += 1;
            if lr.fast_failures >= FAST_FAIL_LIMIT {
                lr.hold_until = Some(now + FAST_FAIL_HOLD_SECS);
                lr.fast_failures = 0;
                log.line(format!(
                    "REFUSING to file tickets for {} until {}: {FAST_FAIL_LIMIT} runners in a row \
                     failed within {FAST_FAIL_SECS} s of admission",
                    rc.name,
                    state::fmt_time(now + FAST_FAIL_HOLD_SECS)
                ));
            }
        } else if end == TicketEnd::Done {
            lr.fast_failures = 0;
        }
        if t.runner_name.is_some() {
            lr.reap_due = true;
        }
        st.ended.push(EndedTicket {
            ticket_id: t.id.clone(),
            for_job: t.for_job,
            run_id: t.run_id,
            ended_at,
            end,
            run_cancel_requested: false,
        });
        live.tickets.remove(&t.id);
        host.forget(&t.id);
    }
    st.tickets = keep;
}

/// Whether `rc`'s runners are due for a reaper listing.
pub fn reap_due(live: &LiveState, rc: &RepoConfig, now: u64) -> bool {
    live.repos
        .get(&rc.name)
        .is_none_or(|r| r.reap_due || r.last_reap_at.is_none_or(|t| now >= t + REAP_INTERVAL_SECS))
}

/// The runners `gh` lists for `rc`, as reconcile sees them.
pub fn runner_obs(rc: &RepoConfig, runners: Vec<crate::github::Runner>) -> Vec<RunnerObs> {
    let prefix = format!("{}-", rc.runner_prefix());
    runners
        .into_iter()
        .map(|r| RunnerObs {
            ours: r
                .name
                .strip_prefix(&prefix)
                .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())),
            id: r.id,
            online: r.online,
            busy: r.busy,
            name: r.name,
        })
        .collect()
}

/// What executing a repository's actions left for the API phase.
#[derive(Debug, Default)]
pub struct Pending {
    /// Runs to cancel.
    pub cancel_runs: Vec<(String, u64)>,
    /// Runners to delete.
    pub reaps: Vec<(String, u64, String)>,
    /// A driver could not be started.
    pub launch_failed: bool,
}

/// Carry out reconcile's local actions for live repository `rc`.
#[allow(clippy::too_many_arguments)]
pub fn execute(
    rc: &RepoConfig,
    st: &mut RepoState,
    live: &mut LiveState,
    host: &Host,
    actions: &[Action],
    now: u64,
    log: &mut Log<'_>,
    pending: &mut Pending,
) {
    for a in actions {
        match a {
            Action::FileTicket {
                job_id,
                run_id,
                workflow,
                job_name,
                head_branch,
                run_number,
                ..
            } => {
                if let Some(until) = live
                    .repos
                    .get(&rc.name)
                    .and_then(|r| r.hold_until)
                    .filter(|u| *u > now)
                {
                    log.line(format!(
                        "{}: not filing for job {job_id}: held until {} after fast failures",
                        rc.name,
                        state::fmt_time(until)
                    ));
                    continue;
                }
                // Unique even when one job is re-ticketed within a second.
                let base = ticket_id(rc, *job_id, now);
                let taken = |id: &str| {
                    st.tickets.iter().any(|t| t.id == id)
                        || st.ended.iter().any(|e| e.ticket_id == id)
                        || live.tickets.contains_key(id)
                        || host.ticket_path(id).exists()
                };
                let mut id = base.clone();
                let mut n = 1;
                while taken(&id) {
                    n += 1;
                    id = format!("{base}-{n}");
                }
                match file_ticket(
                    rc,
                    host,
                    &id,
                    workflow,
                    job_name,
                    head_branch.as_deref(),
                    *run_number,
                ) {
                    Ok(()) => {
                        log.line(format!(
                            "FileTicket {} job {job_id} (run {run_id}, {workflow} / {job_name}): {id}",
                            rc.name
                        ));
                        st.tickets.push(TicketObs {
                            id: id.clone(),
                            for_job: *job_id,
                            run_id: *run_id,
                            filed_at: now,
                            state: TicketState::Waiting,
                            runner_name: None,
                        });
                        live.tickets.insert(
                            id,
                            LiveTicket {
                                repo: rc.name.clone(),
                                ..LiveTicket::default()
                            },
                        );
                    }
                    Err(e) => {
                        log.line(format!(
                            "{}: cannot file a ticket for job {job_id}: {e}",
                            rc.name
                        ));
                        host.forget(&id);
                        pending.launch_failed = true;
                    }
                }
            }
            Action::CancelTicket { ticket_id, .. } => {
                let Some(pos) = st.tickets.iter().position(|t| &t.id == ticket_id) else {
                    continue;
                };
                let t = st.tickets.remove(pos);
                let job = live.tickets.get(ticket_id).and_then(|l| l.blut_job.clone());
                let result = match &job {
                    Some(j) => run_quiet(host, &host.blut, &["cancel".into(), j.into()]),
                    None => run_quiet(
                        host,
                        &host.systemctl,
                        &[
                            "--user".into(),
                            "stop".into(),
                            format!("{ticket_id}.service").into(),
                        ],
                    ),
                };
                match result {
                    Ok(()) => log.line(format!("CancelTicket {} {ticket_id}", rc.name)),
                    Err(e) => log.line(format!(
                        "CancelTicket {} {ticket_id}: {e}; the ticket is dropped anyway",
                        rc.name
                    )),
                }
                st.ended.push(EndedTicket {
                    ticket_id: t.id.clone(),
                    for_job: t.for_job,
                    run_id: t.run_id,
                    ended_at: now,
                    end: TicketEnd::Withdrawn,
                    run_cancel_requested: false,
                });
                live.tickets.remove(ticket_id);
                host.forget(ticket_id);
            }
            Action::CancelRun { repo, run_id, .. } => {
                pending.cancel_runs.push((repo.clone(), *run_id));
            }
            Action::Reap {
                repo,
                runner_id,
                runner_name,
            } => pending
                .reaps
                .push((repo.clone(), *runner_id, runner_name.clone())),
        }
    }
    st.last_actions = actions.to_vec();
    st.last_actions_at = Some(now);
}

fn run_quiet(host: &Host, program: &OsStr, args: &[OsString]) -> Result<(), String> {
    let out = host
        .command(program)
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .map_err(|e| format!("cannot start {}: {e}", program.to_string_lossy()))?;
    if out.status.success() {
        Ok(())
    } else {
        let err = String::from_utf8_lossy(&out.stderr);
        Err(format!(
            "{} exited {}: {}",
            program.to_string_lossy(),
            out.status.code().unwrap_or(-1),
            err.lines()
                .last()
                .unwrap_or("")
                .chars()
                .take(200)
                .collect::<String>()
        ))
    }
}

fn file_ticket(
    rc: &RepoConfig,
    host: &Host,
    id: &str,
    workflow: &str,
    job_name: &str,
    head_branch: Option<&str>,
    run_number: u64,
) -> Result<(), String> {
    let text = ticket_toml(rc, host, id, workflow, job_name)?;
    let path = host.ticket_path(id);
    state::write_private(&path, text.as_bytes())
        .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    let argv = driver_argv(rc, host, id, &path, workflow, head_branch, run_number);
    run_quiet(host, &host.systemd_run, &argv)
}

/// Narrow tokens for live work, minted at most once a tick each.
pub struct LiveApi<'j> {
    jwt: &'j Secret,
    installation: u64,
    repositories: Vec<String>,
    admin: Option<InstallationToken>,
    cancel: Option<InstallationToken>,
}

impl<'j> LiveApi<'j> {
    /// For the live repositories of `cfg`, in `installation`.
    pub fn new(cfg: &GhaConfig, jwt: &'j Secret, installation: u64) -> Self {
        Self {
            jwt,
            installation,
            repositories: cfg
                .repos
                .iter()
                .filter(|r| r.mode == Mode::Live)
                .map(|r| r.short_name().to_string())
                .collect(),
            admin: None,
            cancel: None,
        }
    }

    fn token<F: Forge + ?Sized>(
        &mut self,
        gh: &mut GitHub<'_, F>,
        purpose: Purpose,
    ) -> Result<&Secret, ApiError> {
        let slot = match purpose {
            Purpose::CancelRun => &mut self.cancel,
            _ => &mut self.admin,
        };
        if slot.is_none() {
            let t = gh.mint(self.jwt, self.installation, &self.repositories, purpose)?;
            let requested = purpose.permissions();
            if !auth::grant_within(&requested, &t.permissions) {
                return Err(ApiError {
                    kind: ErrorKind::Refused,
                    msg: format!(
                        "the {} token was granted {}; refusing to use it",
                        purpose.describe(),
                        auth::describe_permissions(&t.permissions)
                    ),
                });
            }
            *slot = Some(t);
        }
        Ok(&slot.as_ref().expect("just minted").token)
    }

    /// The `administration:write` token.
    pub fn admin<F: Forge + ?Sized>(
        &mut self,
        gh: &mut GitHub<'_, F>,
    ) -> Result<&Secret, ApiError> {
        self.token(gh, Purpose::Admin)
    }

    /// The `actions:write` token.
    pub fn cancel<F: Forge + ?Sized>(
        &mut self,
        gh: &mut GitHub<'_, F>,
    ) -> Result<&Secret, ApiError> {
        self.token(gh, Purpose::CancelRun)
    }
}

/// Cancel each run once; mark it in `ended` whatever GitHub answers, except
/// a transient failure or the budget, which the next tick retries.
pub fn cancel_runs<F: Forge + ?Sized>(
    runs: &[(String, u64)],
    api: &mut LiveApi<'_>,
    gh: &mut GitHub<'_, F>,
    repos: &mut BTreeMap<String, RepoState>,
    log: &mut Log<'_>,
) -> Result<(), ApiError> {
    for (repo, run_id) in runs {
        let token = api.cancel(gh)?;
        let done = match gh.cancel_run(token, repo, *run_id) {
            Ok(()) => {
                log.line(format!("CancelRun {repo} run {run_id}"));
                true
            }
            Err(e) if e.kind == ErrorKind::Refused => {
                log.line(format!("CancelRun {repo} run {run_id}: {e}; not retried"));
                true
            }
            Err(e) => {
                log.line(format!(
                    "CancelRun {repo} run {run_id}: {e}; retried next tick"
                ));
                false
            }
        };
        if done && let Some(st) = repos.get_mut(repo) {
            for e in st.ended.iter_mut().filter(|e| e.run_id == *run_id) {
                e.run_cancel_requested = true;
            }
        }
    }
    Ok(())
}

/// Delete the reaper's runners.
pub fn reap<F: Forge + ?Sized>(
    reaps: &[(String, u64, String)],
    api: &mut LiveApi<'_>,
    gh: &mut GitHub<'_, F>,
    log: &mut Log<'_>,
) -> Result<(), ApiError> {
    for (repo, id, name) in reaps {
        let token = api.admin(gh)?;
        match gh.delete_runner(token, repo, *id) {
            Ok(()) => log.line(format!("Reap {repo} runner {id} {name}")),
            Err(e) => log.line(format!("Reap {repo} runner {id} {name}: {e}")),
        }
    }
    Ok(())
}

/// Admission markers waiting for a jitconfig, of live tickets in `repos`.
pub fn pending_markers(
    cfg: &GhaConfig,
    host: &Host,
    repos: &BTreeMap<String, RepoState>,
) -> Vec<(RepoConfig, Admitted)> {
    let mut out = Vec::new();
    for rc in cfg.repos.iter().filter(|r| r.mode == Mode::Live) {
        let Some(st) = repos.get(&rc.name) else {
            continue;
        };
        for t in &st.tickets {
            let dir = host.marker_dir(&t.id);
            if dir.join(SERVED_FILE).exists() || dir.join(JITCONFIG_FILE).exists() {
                continue;
            }
            let Some(a) = read_admitted(host, &t.id) else {
                continue;
            };
            let prefix = format!("{}-", rc.runner_prefix());
            let slot_ok = a
                .runner_name
                .strip_prefix(&prefix)
                .and_then(|n| n.parse::<u32>().ok())
                .is_some_and(|n| n == a.slot && (1..=rc.slots).contains(&n));
            if a.repo != rc.name || a.ticket != t.id || !slot_ok {
                continue;
            }
            out.push((rc.clone(), a));
        }
    }
    out
}

/// Mint a jitconfig for each admitted runner, with the `administration:write`
/// token. A 409 (a registration of that name exists) deletes it and retries
/// once. The config is written beside the marker with mode 0600.
pub fn serve_markers<F: Forge + ?Sized>(
    markers: &[(RepoConfig, Admitted)],
    host: &Host,
    api: &mut LiveApi<'_>,
    gh: &mut GitHub<'_, F>,
    log: &mut Log<'_>,
) -> Result<(), ApiError> {
    for (rc, a) in markers {
        let labels = rc.labels.clone();
        let req = JitRequest {
            name: &a.runner_name,
            runner_group_id: RUNNER_GROUP_ID,
            labels: &labels,
            work_folder: WORK_FOLDER,
        };
        let mut answer = {
            let token = api.admin(gh)?;
            gh.generate_jitconfig(token, &rc.name, &req)
        };
        if matches!(answer, Ok(Jit::Conflict)) {
            log.line(format!(
                "{}: a runner named {} is registered already; deleting it",
                rc.name, a.runner_name
            ));
            let token = api.admin(gh)?;
            for r in gh.runners(token, &rc.name, Some(&a.runner_name))? {
                let token = api.admin(gh)?;
                gh.delete_runner(token, &rc.name, r.id)?;
            }
            let token = api.admin(gh)?;
            answer = gh.generate_jitconfig(token, &rc.name, &req);
        }
        match answer {
            Ok(Jit::Config { runner_id, config }) => {
                let dir = host.marker_dir(&a.ticket);
                let written =
                    state::write_private(&dir.join(JITCONFIG_FILE), config.expose().as_bytes())
                        .and_then(|()| state::write_private(&dir.join(SERVED_FILE), b"1\n"));
                drop(config);
                match written {
                    Ok(()) => log.line(format!(
                        "{}: runner {} (id {runner_id}) registered for ticket {}",
                        rc.name, a.runner_name, a.ticket
                    )),
                    Err(e) => log.line(format!(
                        "{}: cannot hand ticket {} its jitconfig: {e}",
                        rc.name, a.ticket
                    )),
                }
            }
            Ok(Jit::Conflict) => log.line(format!(
                "{}: runner name {} is still taken; the runner will time out and be re-ticketed",
                rc.name, a.runner_name
            )),
            Err(e) if e.kind == ErrorKind::Budget => return Err(e),
            Err(e) => log.line(format!(
                "{}: generate-jitconfig for ticket {}: {e}",
                rc.name, a.ticket
            )),
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A host under `root`, with recording shims for systemd-run, systemctl
    /// and blut. Each call appends `argv: ...` and its environment to
    /// `<root>/calls.log`.
    pub(crate) fn test_host(root: &Path) -> Host {
        let shims = root.join("shims");
        std::fs::create_dir_all(&shims).unwrap();
        let log = root.join("calls.log");
        for name in ["systemd-run", "systemctl", "blut"] {
            let p = shims.join(name);
            std::fs::write(
                &p,
                format!(
                    "#!/bin/sh\n{{ echo \"argv: {name} $*\"; env | sed 's/^/env: /'; }} >> '{}'\nexit 0\n",
                    log.display()
                ),
            )
            .unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
            }
        }
        Host {
            state_dir: root.join("state"),
            runtime_dir: root.join("runtime").join(RUNTIME_SUBDIR),
            jobs_dir: root.join("jobs"),
            data_home: root.join("data"),
            self_exe: PathBuf::from("/opt/bin/blut-gha"),
            boot_id: Some("boot-a".into()),
            systemd_run: shims.join("systemd-run").into(),
            systemctl: shims.join("systemctl").into(),
            blut: shims.join("blut").into(),
            child_env: vec![
                ("PATH", OsString::from("/usr/bin:/bin")),
                ("HOME", root.as_os_str().to_owned()),
            ],
        }
    }

    /// The recorded shim calls.
    pub(crate) fn calls(root: &Path) -> String {
        std::fs::read_to_string(root.join("calls.log")).unwrap_or_default()
    }

    /// Make ticket `id`'s blut job `job` with `state`, as the engine would.
    pub(crate) fn job_dir(host: &Host, id: &str, job: &str, state: &str) -> PathBuf {
        job_dir_at(host, id, job, state, None)
    }

    /// [`job_dir`], with the directory's and the state file's mtime at `at`.
    pub(crate) fn job_dir_at(
        host: &Host,
        id: &str,
        job: &str,
        state: &str,
        at: Option<u64>,
    ) -> PathBuf {
        let dir = host.jobs_dir.join(job);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("planspec.json"),
            format!("{{\"name\": \"{id}\", \"nodes\": []}}"),
        )
        .unwrap();
        std::fs::write(dir.join("launch.json"), "{\"boot_id\": \"boot-a\"}").unwrap();
        std::fs::write(dir.join("state"), state).unwrap();
        if let Some(at) = at {
            let t = std::time::UNIX_EPOCH + std::time::Duration::from_secs(at);
            for p in [dir.join("state"), dir.clone()] {
                std::fs::File::open(&p).unwrap().set_modified(t).unwrap();
            }
        }
        dir
    }

    /// Write ticket `id`'s admission marker, as `blut-gha runner` would.
    pub(crate) fn admit(host: &Host, repo: &str, id: &str, name: &str, slot: u32, at: u64) {
        let dir = host.marker_dir(id);
        std::fs::create_dir_all(&dir).unwrap();
        let a = Admitted {
            repo: repo.into(),
            ticket: id.into(),
            runner_name: name.into(),
            slot,
            admitted_at: at,
        };
        std::fs::write(dir.join(ADMITTED_FILE), serde_json::to_vec(&a).unwrap()).unwrap();
    }

    fn rc(extra: &str) -> RepoConfig {
        GhaConfig::parse(
            &format!(
                "[[repo]]\nname = \"o/alpha\"\nlabels = [\"self-hosted\", \"linux\"]\nslots = 2\n\
                 mode = \"live\"\nneeds = {{ ram = \"16G\" }}\nenv = {{ CARGO_TERM_COLOR = \"always\" }}\n{extra}"
            ),
            Path::new("gha.toml"),
        )
        .unwrap()
        .repos
        .remove(0)
    }

    #[test]
    fn the_driver_runs_in_ci_slice_with_the_project_and_a_ref_carrying_key() {
        let dir = tempfile::tempdir().unwrap();
        let host = test_host(dir.path());
        let r = rc("");
        let id = ticket_id(&r, 9001, 1_800_000_000);
        assert_eq!(id, "blut-gha-alpha-9001-1800000000");
        assert!(safe_id(&id));
        let argv: Vec<String> = driver_argv(
            &r,
            &host,
            &id,
            Path::new("/s/t.toml"),
            "CI",
            Some("main"),
            12,
        )
        .into_iter()
        .map(|a| a.into_string().unwrap())
        .collect();
        let joined = argv.join(" ");
        assert!(argv.contains(&"--slice=ci.slice".to_string()), "{joined}");
        assert!(argv.contains(&format!("--unit={id}")));
        assert!(
            joined.contains("run --class ci --pool gha-alpha --wait 23h"),
            "{joined}"
        );
        assert!(joined.contains("--project github.com/o/alpha"), "{joined}");
        assert!(
            joined.contains(
                "--supersede github.com/o/alpha:CI@refs/heads/main --supersede-ref refs/heads/main --generation 12"
            ),
            "{joined}"
        );
        assert_eq!(argv.last().unwrap(), "/s/t.toml");
        // Without a branch: no ref, the key without one.
        let argv: Vec<String> = driver_argv(&r, &host, &id, Path::new("/s/t.toml"), "CI", None, 3)
            .into_iter()
            .map(|a| a.into_string().unwrap())
            .collect();
        assert!(!argv.contains(&"--supersede-ref".to_string()));
        assert!(argv.contains(&"github.com/o/alpha:CI".to_string()));
    }

    #[test]
    fn the_ticket_file_is_one_at_most_once_runner_node() {
        let dir = tempfile::tempdir().unwrap();
        let host = test_host(dir.path());
        let text = ticket_toml(&rc(""), &host, "blut-gha-alpha-1-2", "CI", "build").unwrap();
        let doc: toml::Table = toml::from_str(&text).unwrap();
        assert_eq!(doc["version"].as_integer(), Some(1));
        let node = &doc["node"].as_array().unwrap()[0];
        assert_eq!(node["effect"].as_str(), Some("at_most_once"));
        assert_eq!(node["needs"].as_str(), Some("ram=16G"));
        assert_eq!(node["label"].as_str(), Some("gha o/alpha CI/build"));
        assert_eq!(node["env"]["CARGO_TERM_COLOR"].as_str(), Some("always"));
        let run: Vec<&str> = node["run"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(
            &run[..6],
            [
                "/opt/bin/blut-gha",
                "runner",
                "--repo",
                "o/alpha",
                "--ticket",
                "blut-gha-alpha-1-2"
            ]
        );
        let work = dir.path().join("data/blut-gha/o-alpha");
        assert!(
            run.windows(2)
                .any(|w| w == ["--work-root", work.to_str().unwrap()])
        );
        assert!(
            run.windows(2)
                .any(|w| w == ["--runner-prefix", "alpha-local"])
        );
        assert!(!text.contains("BLUT_GHA_"));
    }

    #[test]
    fn job_dirs_decide_how_a_ticket_ended() {
        let dir = tempfile::tempdir().unwrap();
        let host = test_host(dir.path());
        for (state, origin, want) in [
            ("done", None, JobLook::Ended(TicketEnd::Done, None)),
            ("failed", None, JobLook::Ended(TicketEnd::TempFail, None)),
            ("cancelled", None, JobLook::Ended(TicketEnd::Signal, None)),
            (
                "cancelled",
                Some(r#"{"origin":"user","by":"me@host"}"#),
                JobLook::Ended(TicketEnd::User, None),
            ),
            (
                "cancelled",
                Some(r#"{"origin":"supersede","by_job":"j2"}"#),
                JobLook::Ended(TicketEnd::Supersede, None),
            ),
            (
                "cancelled",
                Some("not json"),
                JobLook::Ended(TicketEnd::User, None),
            ),
            ("queued", None, JobLook::Waiting),
            ("running", None, JobLook::Running),
        ] {
            let d = job_dir(&host, "t", "j", state);
            let _ = std::fs::remove_file(d.join(CANCEL_ORIGIN_FILE));
            if let Some(o) = origin {
                std::fs::write(d.join(CANCEL_ORIGIN_FILE), o).unwrap();
            }
            let got = match look(&host, "j") {
                JobLook::Ended(e, _) => JobLook::Ended(e, None),
                other => other,
            };
            assert_eq!(got, want, "{state} {origin:?}");
        }
        // A live job of an earlier boot, or with its driver gone, was signalled.
        let d = job_dir(&host, "t", "j", "running");
        std::fs::write(d.join("launch.json"), "{\"boot_id\": \"boot-old\"}").unwrap();
        assert_eq!(look(&host, "j"), JobLook::Ended(TicketEnd::Signal, None));
        let d = job_dir(&host, "t", "j", "queued");
        std::fs::write(d.join("pid"), "4294967").unwrap();
        assert_eq!(look(&host, "j"), JobLook::Ended(TicketEnd::Signal, None));
        std::fs::write(d.join("pid"), std::process::id().to_string()).unwrap();
        assert_eq!(look(&host, "j"), JobLook::Waiting);
    }

    #[test]
    fn the_reaper_sees_only_our_numbered_runners() {
        let r = rc("");
        let mk = |id, name: &str| crate::github::Runner {
            id,
            name: name.into(),
            online: false,
            busy: false,
        };
        let obs = runner_obs(
            &r,
            vec![
                mk(1, "alpha-local-1"),
                mk(2, "alpha-local-12"),
                mk(3, "alpha-local-x"),
                mk(4, "alpha-local-"),
                mk(5, "hpr-local-1"),
                mk(6, "alpha-local-1-extra"),
            ],
        );
        let ours: Vec<u64> = obs.iter().filter(|o| o.ours).map(|o| o.id).collect();
        assert_eq!(ours, [1, 2]);
    }

    #[test]
    fn the_shipped_example_config_parses() {
        let cfg = GhaConfig::parse(
            include_str!("../../../contrib/gha.toml.example"),
            Path::new("contrib/gha.toml.example"),
        )
        .unwrap();
        assert_eq!(cfg.repos[1].runner_prefix(), "hpr-local");
        assert_eq!(cfg.repos[0].max_job_secs, 900);
    }

    #[test]
    fn needs_become_blut_needs_syntax() {
        let t: toml::Table = toml::from_str("ram = \"16G\"\ncpu = 4").unwrap();
        assert_eq!(needs_spec(&t).unwrap().as_deref(), Some("cpu=4,ram=16G"));
        assert_eq!(needs_spec(&toml::Table::new()).unwrap(), None);
        let bad: toml::Table = toml::from_str("ram = \"1,gpu=1\"").unwrap();
        assert!(needs_spec(&bad).is_err());
    }
}
