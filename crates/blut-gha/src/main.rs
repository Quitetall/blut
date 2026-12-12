// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut-gha` (#140): just-in-time GitHub Actions runners for private
//! repositories, admitted through the local queue. This build is SHADOW MODE
//! only: each tick decides which runner tickets the queue should hold and
//! records the decisions in the snapshot, and starts nothing.
//!
//! `blut-gha poll --once` is one tick, run by a user timer (there is no
//! daemon and no HTTP server):
//! 1. the budget gate: below the reserve, in a back-off, or before the
//!    adaptive interval, the tick makes no request at all;
//! 2. the App JWT, the installation, and a 1-hour token narrowed to the
//!    gha.toml repositories with `actions:read, metadata:read`;
//! 3. the scope check: if the installation's repositories differ from
//!    gha.toml, exit 78 and act on nothing;
//! 4. per repository, the visibility allow-list, then the queued and
//!    in-progress runs (conditional requests) and the jobs of runs that
//!    changed or still have queued jobs;
//! 5. reconcile, the shadow ledger, the snapshot.
//!
//! `blut-gha status` prints the snapshot and makes no API calls.
//!
//! Exit codes: 0 done (including a held or skipped tick), 2 usage, 70 an
//! internal error, 75 a transient failure, 78 a configuration problem, a
//! scope mismatch or a refused repository (EX_CONFIG: stays down and visible).

mod auth;
mod budget;
mod config;
mod github;
mod reconcile;
mod state;
mod visibility;

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{OsStr, OsString};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use clap::{Parser, Subcommand};

use crate::auth::{AppCredentials, CredError, Purpose, Secret};
use crate::budget::{Gate, WaitReason};
use crate::config::{GhaConfig, RepoConfig};
use crate::github::{ApiError, ErrorKind, Forge, GitHub, Listing, RunList, RunObs};
use crate::reconcile::{
    Action, JobStatus, Observation, RepoObservation, RepoPolicy, TicketObs, TicketState,
};
use crate::state::{
    InstallationRecord, JobsCache, ListCache, Outcome, RepoState, Snapshot, TickRecord,
};
use crate::visibility::{Refusals, Visibility};

/// Done.
pub const EXIT_OK: u8 = 0;
/// Bad arguments.
pub const EXIT_USAGE: u8 = 2;
/// EX_SOFTWARE: an internal error.
pub const EXIT_SOFTWARE: u8 = 70;
/// EX_TEMPFAIL: try again next tick.
pub const EXIT_TEMPFAIL: u8 = 75;
/// EX_CONFIG: a problem that stays until a person fixes it.
pub const EXIT_CONFIG: u8 = 78;

/// The only variables a child process of blut-gha ever receives. `secrets
/// run` exports the whole store into blut-gha's environment, so every child
/// starts from an empty one.
pub const CHILD_ENV: [&str; 5] = [
    "PATH",
    "HOME",
    "LANG",
    "XDG_RUNTIME_DIR",
    "DBUS_SESSION_BUS_ADDRESS",
];

#[derive(Parser)]
#[command(
    name = "blut-gha",
    version,
    about = "Just-in-time GitHub Actions runners for private repositories, admitted through the BLUT queue (shadow mode)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// One poll tick. Run it from a timer: blut-gha has no daemon.
    Poll {
        /// Required: poll once and exit.
        #[arg(long)]
        once: bool,
        /// gha.toml (default: $BLUT_GHA_CONFIG, else ~/.config/blut/gha.toml).
        #[arg(long)]
        config: Option<PathBuf>,
    },
    /// Print the last snapshot. Makes no API calls.
    Status {
        /// Print the snapshot JSON.
        #[arg(long)]
        json: bool,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let env = |k: &str| std::env::var_os(k);
    let mut stderr = std::io::stderr().lock();
    let mut log = Log { out: &mut stderr };
    let code = match cli.cmd {
        Cmd::Poll { once, config } => run_poll(once, config, &env, &mut log),
        Cmd::Status { json } => run_status(json, &env, &mut std::io::stdout().lock(), &mut log),
    };
    ExitCode::from(code)
}

/// Log lines to stderr (journald under the timer).
pub(crate) struct Log<'w> {
    out: &'w mut dyn Write,
}

impl Log<'_> {
    fn line(&mut self, s: impl AsRef<str>) {
        let _ = writeln!(self.out, "blut-gha: {}", s.as_ref());
    }
}

type Env<'a> = &'a dyn Fn(&str) -> Option<OsString>;

/// A command whose environment holds only [`CHILD_ENV`], read through `env`.
#[allow(
    dead_code,
    reason = "live mode (S4-gha-live) starts children through it; shadow mode starts none"
)]
pub(crate) fn child_command(program: &OsStr, env: Env<'_>) -> Command {
    let mut cmd = Command::new(program);
    cmd.env_clear();
    for name in CHILD_ENV {
        if let Some(v) = env(name) {
            cmd.env(name, v);
        }
    }
    cmd
}

fn run_poll(once: bool, config: Option<PathBuf>, env: Env<'_>, log: &mut Log<'_>) -> u8 {
    if !once {
        log.line("blut-gha has no daemon: run `blut-gha poll --once` from a timer");
        return EXIT_USAGE;
    }
    let path = match config.map_or_else(|| config::default_path(env), Ok) {
        Ok(p) => p,
        Err(e) => {
            log.line(e.0);
            return EXIT_CONFIG;
        }
    };
    let cfg = match GhaConfig::load(&path) {
        Ok(c) => c,
        Err(e) => {
            log.line(e.0);
            return EXIT_CONFIG;
        }
    };
    if cfg.any_live() {
        log.line(format!(
            "{}: mode = \"live\" needs the live executor, which this build does not have; \
             refusing to run (set mode = \"shadow\")",
            path.display()
        ));
        return EXIT_CONFIG;
    }
    let dir = match state::state_dir(env) {
        Ok(d) => d,
        Err(e) => {
            log.line(e);
            return EXIT_CONFIG;
        }
    };
    let _lock = match state::TickLock::acquire(&dir) {
        Ok(Some(l)) => l,
        Ok(None) => {
            log.line("another tick holds the state lock; skipping");
            return EXIT_OK;
        }
        Err(e) => {
            log.line(format!("cannot lock {}: {e}", dir.display()));
            return EXIT_TEMPFAIL;
        }
    };
    let base = match github::api_base(env) {
        Ok(b) => b,
        Err(e) => {
            log.line(e);
            return EXIT_CONFIG;
        }
    };
    let mut forge = match github::ReqwestForge::new(&base) {
        Ok(f) => f,
        Err(e) => {
            log.line(e);
            return EXIT_SOFTWARE;
        }
    };
    let creds = || AppCredentials::from_env(env);
    poll_once(&cfg, &dir, &creds, &mut forge, state::now_unix(), log)
}

/// What a tick did.
struct Report {
    code: u8,
    outcome: Outcome,
    message: String,
    active: bool,
    changed: bool,
}

impl Report {
    fn new(code: u8, outcome: Outcome, message: impl Into<String>) -> Self {
        Self {
            code,
            outcome,
            message: message.into(),
            active: false,
            changed: false,
        }
    }

    fn from_api(e: &ApiError, what: &str) -> Self {
        match e.kind {
            ErrorKind::Budget => Self::new(EXIT_OK, Outcome::Held, format!("{what}: {e}")),
            ErrorKind::Transient => {
                Self::new(EXIT_TEMPFAIL, Outcome::Failed, format!("{what}: {e}"))
            }
            ErrorKind::Refused => Self::new(EXIT_CONFIG, Outcome::Refused, format!("{what}: {e}")),
        }
    }
}

/// One tick at `now`, against `forge`, with state in `dir`.
pub(crate) fn poll_once<F: Forge + ?Sized>(
    cfg: &GhaConfig,
    dir: &Path,
    creds: &dyn Fn() -> Result<AppCredentials, CredError>,
    forge: &mut F,
    now: u64,
    log: &mut Log<'_>,
) -> u8 {
    let mut snap = match Snapshot::load(dir) {
        Ok(Some(s)) => s,
        Ok(None) => Snapshot::default(),
        Err(e) => {
            log.line(format!("{e}; starting from an empty snapshot"));
            Snapshot::default()
        }
    };
    snap.sync_config(cfg);
    let reserve = cfg.budget.reserve;
    // A standing refusal keeps every tick at exit 78, polled or not.
    let refusals = Refusals::new(dir);
    let refused: Vec<&str> = cfg
        .repos
        .iter()
        .filter(|r| refusals.get(&r.name).is_some())
        .map(|r| r.name.as_str())
        .collect();
    let (mut report, requests, not_modified) = match snap.budget.gate(now, reserve) {
        // The timer fires every 30 s; the adaptive interval skips quietly.
        Gate::Wait {
            why: WaitReason::Interval,
            ..
        } => {
            if refused.is_empty() {
                // A standing configuration problem (a scope mismatch, say)
                // keeps its exit 78 between polls, so the timer unit stays
                // visibly failed until a person fixes it.
                if snap.tick.exit_code == EXIT_CONFIG {
                    log.line(format!(
                        "standing problem from the last poll: {}",
                        snap.tick.message
                    ));
                    return EXIT_CONFIG;
                }
                return EXIT_OK;
            }
            log.line(format!(
                "REFUSING {}: standing refusal (blut-gha status shows the file to delete)",
                refused.join(", ")
            ));
            return EXIT_CONFIG;
        }
        Gate::Wait { until, why } => {
            let msg = format!(
                "budget hold ({}): no requests until {} ({} remaining, reserve {reserve})",
                why.as_str(),
                state::fmt_time(until),
                snap.budget
                    .remaining
                    .map_or_else(|| "?".to_string(), |r| r.to_string())
            );
            log.line(&msg);
            (Report::new(EXIT_OK, Outcome::Held, msg), 0, 0)
        }
        Gate::Go => tick(cfg, dir, creds, forge, now, &mut snap, log),
    };
    if report.code == EXIT_OK && !refused.is_empty() {
        report.code = EXIT_CONFIG;
        report.message = format!("{}; refused: {}", report.message, refused.join(", "));
    }
    // A held tick keeps the cadence, and so does a tick that made no request
    // (missing credentials, a bad key): the fix is retried on the next timer
    // firing. Every other tick restarts it.
    if report.outcome != Outcome::Held && requests > 0 {
        snap.budget.finish_tick(now, report.active, report.changed);
    }
    snap.tick = TickRecord {
        started_at: now,
        outcome: report.outcome,
        exit_code: report.code,
        message: report.message,
        requests,
        not_modified,
        active: report.active,
        changed: report.changed,
    };
    if let Err(e) = snap.save(dir, now) {
        log.line(format!(
            "cannot write the snapshot in {}: {e}",
            dir.display()
        ));
        return report.code.max(EXIT_TEMPFAIL);
    }
    report.code
}

/// The requesting part of a tick. Returns the report and the request counts.
fn tick<F: Forge + ?Sized>(
    cfg: &GhaConfig,
    dir: &Path,
    creds: &dyn Fn() -> Result<AppCredentials, CredError>,
    forge: &mut F,
    now: u64,
    snap: &mut Snapshot,
    log: &mut Log<'_>,
) -> (Report, u32, u32) {
    let creds = match creds() {
        Ok(c) => c,
        Err(e) => {
            log.line(&e.0);
            return (Report::new(EXIT_CONFIG, Outcome::ConfigError, e.0), 0, 0);
        }
    };
    let jwt = match creds.jwt(now) {
        Ok(j) => j,
        Err(e) => {
            log.line(&e.0);
            return (Report::new(EXIT_CONFIG, Outcome::ConfigError, e.0), 0, 0);
        }
    };
    let app_id = creds.app_id().to_string();
    drop(creds);
    let Snapshot {
        budget,
        repos,
        installation,
        ..
    } = snap;
    let mut gh = GitHub::new(forge, budget, cfg.budget.reserve, now);
    let report = tick_with(
        cfg,
        dir,
        &app_id,
        &jwt,
        &mut gh,
        now,
        repos,
        installation,
        log,
    );
    drop(jwt);
    let counts = (gh.requests, gh.not_modified);
    (report, counts.0, counts.1)
}

#[allow(clippy::too_many_arguments)]
fn tick_with<F: Forge + ?Sized>(
    cfg: &GhaConfig,
    dir: &Path,
    app_id: &str,
    jwt: &Secret,
    gh: &mut GitHub<'_, F>,
    now: u64,
    repos: &mut BTreeMap<String, RepoState>,
    installation: &mut Option<InstallationRecord>,
    log: &mut Log<'_>,
) -> Report {
    // The installation.
    let inst = match cfg.app.installation_id {
        Some(id) => gh.installation(jwt, id),
        None => discover_installation(cfg, jwt, gh),
    };
    let inst = match inst {
        Ok(i) => i,
        Err(e) => return logged(log, Report::from_api(&e, "installation")),
    };
    if inst.repository_selection == "all" {
        let r = Report::new(
            EXIT_CONFIG,
            Outcome::ScopeMismatch,
            format!(
                "scope: installation {} covers ALL of the owner's repositories, not just \
                 gha.toml's; set it to \"Only select repositories\". Acting on nothing.",
                inst.id
            ),
        );
        return logged(log, r);
    }

    // The poll token: the served repositories, actions:read + metadata:read.
    let token = match gh.mint(jwt, inst.id, &cfg.short_names(), Purpose::Poll) {
        Ok(t) => t,
        Err(e) => return logged(log, Report::from_api(&e, "poll token")),
    };
    let requested = Purpose::Poll.permissions();
    if !auth::grant_within(&requested, &token.permissions) {
        let r = Report::new(
            EXIT_CONFIG,
            Outcome::Refused,
            format!(
                "the poll token was granted {} for a request of {}; refusing to use it",
                auth::describe_permissions(&token.permissions),
                auth::describe_permissions(&requested)
            ),
        );
        return logged(log, r);
    }

    // The scope check: the installation's repositories must be gha.toml's.
    let listed = match gh.installation_repositories(&token.token) {
        Ok(l) => l,
        Err(e) => return logged(log, Report::from_api(&e, "scope check")),
    };
    let want: BTreeSet<String> = cfg
        .repo_names()
        .iter()
        .map(|n| n.to_ascii_lowercase())
        .collect();
    let got: BTreeSet<String> = listed.iter().map(|n| n.to_ascii_lowercase()).collect();
    // The token's own list, when GitHub gives one, must be gha.toml's too.
    let token_repos: BTreeSet<String> = token
        .repositories
        .iter()
        .map(|n| n.to_ascii_lowercase())
        .collect();
    *installation = Some(InstallationRecord {
        id: inst.id,
        repository_selection: inst.repository_selection.clone(),
        repositories: listed.clone(),
        poll_permissions: token.permissions.clone(),
        poll_token_expires_at: token.expires_at.clone(),
    });
    if !token_repos.is_empty() && token_repos != want {
        let r = Report::new(
            EXIT_CONFIG,
            Outcome::ScopeMismatch,
            format!(
                "scope: the poll token covers {token_repos:?}, gha.toml lists {want:?}. Acting on nothing."
            ),
        );
        return logged(log, r);
    }
    if want != got {
        let extra: Vec<_> = got.difference(&want).cloned().collect();
        let missing: Vec<_> = want.difference(&got).cloned().collect();
        let r = Report::new(
            EXIT_CONFIG,
            Outcome::ScopeMismatch,
            format!(
                "scope: installation {} lists repositories that differ from gha.toml \
                 (not in gha.toml: {extra:?}; not in the installation: {missing:?}). \
                 Acting on nothing.",
                inst.id
            ),
        );
        return logged(log, r);
    }
    log.line(format!(
        "App {} installation {}: {} repositories, as gha.toml; poll token {}",
        app_id,
        inst.id,
        listed.len(),
        auth::describe_permissions(&token.permissions)
    ));

    // Per repository.
    let refusals = Refusals::new(dir);
    let mut code = EXIT_OK;
    let mut outcome = Outcome::Ok;
    let mut notes = Vec::new();
    let mut observed = Vec::new();
    let mut active = false;
    let mut changed = false;
    let mut budget_stop = false;
    for rc in &cfg.repos {
        let st = repos.entry(rc.name.clone()).or_default();
        st.served = false;
        if let Some(r) = refusals.get(&rc.name) {
            log.line(format!(
                "REFUSING {}: refused since {} ({}). Delete {} to serve it again.",
                rc.name,
                state::fmt_time(r.since),
                r.reason,
                refusals.path(&rc.name).display()
            ));
            notes.push(format!("{} refused", rc.name));
            code = EXIT_CONFIG;
            outcome = Outcome::Refused;
            continue;
        }
        if budget_stop {
            continue;
        }
        let vis = match gh.visibility(&token.token, &rc.name) {
            Ok(v) => v,
            Err(e) => {
                log.line(format!("{}: {e}; polling stops for this tick", rc.name));
                notes.push(format!("budget stop at {}", rc.name));
                budget_stop = true;
                continue;
            }
        };
        st.visibility = Some(vis);
        match vis {
            Visibility::Private => {}
            Visibility::Public => {
                let reason = "the repository reads public (.private == false)";
                if let Err(e) = refusals.refuse(&rc.name, now, reason) {
                    log.line(format!(
                        "cannot write {}: {e}",
                        refusals.path(&rc.name).display()
                    ));
                }
                for line in visibility::public_refusal_lines(&rc.name, &refusals.path(&rc.name)) {
                    log.line(line);
                }
                notes.push(format!("{} refused: public", rc.name));
                code = EXIT_CONFIG;
                outcome = Outcome::Refused;
                continue;
            }
            _ => {
                log.line(format!(
                    "{}: visibility is UNREADABLE; skipping it this tick. A repository does \
                     not become public by being briefly unreachable.",
                    rc.name
                ));
                notes.push(format!("{} skipped: visibility unreadable", rc.name));
                continue;
            }
        }
        match observe_repo(gh, &token.token, rc, st, log) {
            Ok(o) => {
                active |= o.active;
                changed |= o.changed;
                st.served = true;
                st.observed_at = Some(now);
                observed.push(rc);
            }
            Err(e) if e.kind == ErrorKind::Budget => {
                log.line(format!("{}: {e}; polling stops for this tick", rc.name));
                notes.push(format!("budget stop at {}", rc.name));
                budget_stop = true;
            }
            Err(e) => {
                log.line(format!("{}: {e}; skipping it this tick", rc.name));
                notes.push(format!("{} skipped: {e}", rc.name));
            }
        }
    }
    drop(token);

    // Decide, and keep the decisions (shadow mode acts on nothing).
    let obs = Observation {
        now,
        repos: observed
            .iter()
            .map(|rc| observation_of(rc, &repos[&rc.name]))
            .collect(),
    };
    let actions = reconcile::reconcile(&obs);
    for rc in &observed {
        let st = repos.get_mut(&rc.name).expect("observed repos have state");
        let mine: Vec<Action> = actions
            .iter()
            .filter(|a| action_repo(a) == rc.name)
            .cloned()
            .collect();
        for a in &mine {
            log.line(format!("shadow {}", describe_action(a)));
        }
        apply_shadow(st, &mine, now);
        st.recount(&rc.label_set());
    }

    let message = if notes.is_empty() {
        format!("polled {} repositories", observed.len())
    } else {
        format!(
            "polled {} repositories; {}",
            observed.len(),
            notes.join("; ")
        )
    };
    Report {
        code,
        outcome,
        message,
        active,
        changed,
    }
}

fn logged(log: &mut Log<'_>, r: Report) -> Report {
    log.line(&r.message);
    r
}

fn discover_installation<F: Forge + ?Sized>(
    cfg: &GhaConfig,
    jwt: &Secret,
    gh: &mut GitHub<'_, F>,
) -> Result<github::Installation, ApiError> {
    let mut found: Option<github::Installation> = None;
    for rc in &cfg.repos {
        let i = gh.installation_for_repo(jwt, &rc.name)?;
        match &found {
            Some(f) if f.id != i.id => {
                return Err(ApiError {
                    kind: ErrorKind::Refused,
                    msg: format!(
                        "{} belongs to installation {}, another repository to {}: every \
                         served repository must be in one installation",
                        rc.name, i.id, f.id
                    ),
                });
            }
            Some(_) => {}
            None => found = Some(i),
        }
    }
    found.ok_or_else(|| ApiError {
        kind: ErrorKind::Refused,
        msg: "no repository to discover the installation from".into(),
    })
}

/// What observing one repository found.
struct Observed {
    active: bool,
    changed: bool,
}

/// Read one repository's runs and jobs into `st`. On any error `st` is left
/// as it was, so the repository is simply skipped this tick.
fn observe_repo<F: Forge + ?Sized>(
    gh: &mut GitHub<'_, F>,
    token: &Secret,
    rc: &RepoConfig,
    st: &mut RepoState,
    log: &mut Log<'_>,
) -> Result<Observed, ApiError> {
    let mut changed = false;
    let mut lists = BTreeMap::new();
    for list in RunList::ALL {
        let old = st.lists.get(&list);
        let etag = old.and_then(|c| c.etag.as_deref());
        let cache = match gh.runs(token, &rc.name, list, etag)? {
            Listing::NotModified => old.cloned().unwrap_or_default(),
            Listing::Fresh {
                etag,
                hash,
                items,
                total,
            } => {
                changed |= old.is_none_or(|c| c.hash != hash);
                if total > items.len() as u64 {
                    log.line(format!(
                        "{}: {total} {} runs, reading the first {}",
                        rc.name,
                        list.as_str(),
                        items.len()
                    ));
                }
                ListCache {
                    etag,
                    hash,
                    total,
                    runs: items,
                }
            }
        };
        lists.insert(list, cache);
    }

    // The active runs, latest answer first (a run can move lists between calls).
    let mut runs: BTreeMap<u64, &RunObs> = BTreeMap::new();
    for cache in lists.values() {
        for r in &cache.runs {
            runs.insert(r.id, r);
        }
    }
    let mut jobs = BTreeMap::new();
    for (id, run) in &runs {
        let old = st.jobs.get(id);
        // A job leaving the queue may not touch its run's updated_at, so a run
        // that still has queued jobs is read again (conditionally).
        let stale = old.is_none_or(|c| {
            c.updated_at != run.updated_at || c.jobs.iter().any(|j| j.status == JobStatus::Queued)
        });
        let cache = if stale {
            let etag = old.and_then(|c| c.etag.as_deref());
            match gh.jobs(token, &rc.name, run, etag)? {
                Listing::NotModified => {
                    let mut c = old.cloned().unwrap_or_default();
                    c.updated_at = run.updated_at.clone();
                    c
                }
                Listing::Fresh {
                    etag, hash, items, ..
                } => {
                    changed |= old.is_none_or(|c| c.hash != hash);
                    JobsCache {
                        updated_at: run.updated_at.clone(),
                        etag,
                        hash,
                        jobs: items
                            .into_iter()
                            .filter(|j| {
                                matches!(
                                    j.status,
                                    JobStatus::Queued | JobStatus::InProgress | JobStatus::Waiting
                                )
                            })
                            .collect(),
                    }
                }
            }
        } else {
            old.cloned().unwrap_or_default()
        };
        jobs.insert(*id, cache);
    }
    if st.jobs.keys().any(|id| !jobs.contains_key(id)) {
        changed = true;
    }
    let active = !runs.is_empty();
    st.lists = lists;
    st.jobs = jobs;
    // Ended tickets are kept while their job is still around.
    let live: BTreeSet<u64> = st.all_jobs().map(|j| j.id).collect();
    st.ended.retain(|e| live.contains(&e.for_job));
    Ok(Observed { active, changed })
}

fn observation_of(rc: &RepoConfig, st: &RepoState) -> RepoObservation {
    RepoObservation {
        repo: rc.name.clone(),
        labels: rc.label_key(),
        policy: RepoPolicy {
            max_waiting: rc.max_waiting(),
            on_blut_cancel: rc.on_blut_cancel,
            on_supersede: rc.on_supersede,
        },
        jobs: st.all_jobs().cloned().collect(),
        active_runs: st.jobs.keys().copied().collect(),
        tickets: st.tickets.clone(),
        ended: st.ended.clone(),
        // Listing runners needs administration access; a poll tick has none.
        runners: None,
    }
}

fn action_repo(a: &Action) -> &str {
    match a {
        Action::FileTicket { repo, .. }
        | Action::CancelTicket { repo, .. }
        | Action::CancelRun { repo, .. }
        | Action::Reap { repo, .. } => repo,
    }
}

fn describe_action(a: &Action) -> String {
    match a {
        Action::FileTicket {
            repo,
            job_id,
            run_id,
            workflow,
            job_name,
            ..
        } => format!("FileTicket {repo} job {job_id} (run {run_id}, {workflow} / {job_name})"),
        Action::CancelTicket {
            repo, ticket_id, ..
        } => format!("CancelTicket {repo} {ticket_id}"),
        Action::CancelRun {
            repo,
            run_id,
            because,
        } => format!(
            "CancelRun {repo} run {run_id} ({because:?}; needs {})",
            Purpose::CancelRun.describe()
        ),
        Action::Reap {
            repo,
            runner_id,
            runner_name,
        } => format!(
            "Reap {repo} runner {runner_id} {runner_name} (needs {})",
            Purpose::Admin.describe()
        ),
    }
}

/// Shadow mode: keep the tickets blut-gha WOULD hold, so the next tick counts
/// against them, and record the decisions. Nothing is started.
fn apply_shadow(st: &mut RepoState, actions: &[Action], now: u64) {
    for a in actions {
        match a {
            Action::FileTicket { job_id, run_id, .. } => st.tickets.push(TicketObs {
                id: format!("shadow-{job_id}-{now}"),
                for_job: *job_id,
                run_id: *run_id,
                filed_at: now,
                state: TicketState::Waiting,
                runner_name: None,
            }),
            Action::CancelTicket { ticket_id, .. } => st.tickets.retain(|t| &t.id != ticket_id),
            Action::CancelRun { run_id, .. } => {
                for e in st.ended.iter_mut().filter(|e| e.run_id == *run_id) {
                    e.run_cancel_requested = true;
                }
            }
            Action::Reap { .. } => {}
        }
    }
    st.last_actions = actions.to_vec();
    st.last_actions_at = Some(now);
}

fn run_status(json: bool, env: Env<'_>, out: &mut dyn Write, log: &mut Log<'_>) -> u8 {
    let dir = match state::state_dir(env) {
        Ok(d) => d,
        Err(e) => {
            log.line(e);
            return EXIT_CONFIG;
        }
    };
    let snap = match Snapshot::load(&dir) {
        Ok(Some(s)) => s,
        Ok(None) => {
            let _ = writeln!(
                out,
                "blut-gha: no tick has run yet ({} is empty)",
                dir.display()
            );
            return EXIT_OK;
        }
        Err(e) => {
            log.line(e);
            return EXIT_SOFTWARE;
        }
    };
    let text = if json {
        serde_json::to_string_pretty(&snap).unwrap_or_default() + "\n"
    } else {
        render_status(&snap, &dir)
    };
    if out.write_all(text.as_bytes()).is_err() {
        return EXIT_SOFTWARE;
    }
    EXIT_OK
}

fn render_status(s: &Snapshot, dir: &Path) -> String {
    let mut o = String::new();
    let t = &s.tick;
    let b = &s.budget;
    let mut line = |l: String| {
        o.push_str(&l);
        o.push('\n');
    };
    line(format!(
        "snapshot: {}",
        dir.join(state::SNAPSHOT_FILE).display()
    ));
    line(format!(
        "last tick: {}  {:?} (exit {})  {} requests, {} not modified",
        state::fmt_time(t.started_at),
        t.outcome,
        t.exit_code,
        t.requests,
        t.not_modified
    ));
    if !t.message.is_empty() {
        line(format!("  {}", t.message));
    }
    line(format!(
        "cadence: every {} s{}",
        b.interval_secs,
        b.last_tick_at
            .map(|l| format!(", next after {}", state::fmt_time(l + b.interval_secs)))
            .unwrap_or_default()
    ));
    line(format!(
        "budget: {} of {} remaining{}{}",
        b.remaining.map_or_else(|| "?".into(), |r| r.to_string()),
        b.limit.map_or_else(|| "?".into(), |r| r.to_string()),
        b.reset_at
            .map(|r| format!(", resets {}", state::fmt_time(r)))
            .unwrap_or_default(),
        b.backoff_until
            .filter(|u| *u > t.started_at)
            .map(|u| format!(", backing off until {}", state::fmt_time(u)))
            .unwrap_or_default()
    ));
    if let Some(i) = &s.installation {
        line(format!(
            "installation {} ({}): poll token {}",
            i.id,
            i.repository_selection,
            auth::describe_permissions(&i.poll_permissions)
        ));
    }
    for (name, r) in &s.repos {
        let m = &r.summary;
        line(format!(
            "{name}  [{}]  {}  {}",
            match r.mode {
                config::Mode::Live => "live",
                _ => "shadow",
            },
            match r.visibility {
                Some(Visibility::Private) => "private",
                Some(Visibility::Public) => "PUBLIC",
                Some(_) => "visibility unreadable",
                None => "not read yet",
            },
            if r.served { "served" } else { "not served" }
        ));
        line(format!(
            "  runs: {} queued, {} in progress; jobs: {} queued ({} matching), {} in progress; \
             tickets: {} waiting",
            m.queued_runs,
            m.in_progress_runs,
            m.queued_jobs,
            m.matching_jobs,
            m.in_progress_jobs,
            m.waiting_tickets
        ));
        for a in &r.last_actions {
            line(format!("  last: {}", describe_action(a)));
        }
    }
    let refused = dir.join("refused");
    if let Ok(entries) = std::fs::read_dir(&refused) {
        for e in entries.flatten() {
            line(format!(
                "REFUSED: {} (delete it to serve the repository again)",
                e.path().display()
            ));
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::tests::test_creds;
    use crate::github::Method;
    use crate::github::fixture::{FixtureForge, json, with};
    use serde_json::json as j;

    const NOW: u64 = 1_800_000_000;
    const INST: u64 = 77;

    fn cfg(extra_repo: &str) -> GhaConfig {
        GhaConfig::parse(
            &format!(
                "[app]\ninstallation_id = {INST}\n\
                 [[repo]]\nname = \"o/alpha\"\nlabels = [\"self-hosted\", \"linux\"]\nslots = 2\n\
                 [[repo]]\nname = \"o/beta\"\nlabels = [\"self-hosted\"]\n{extra_repo}"
            ),
            Path::new("gha.toml"),
        )
        .unwrap()
    }

    fn rate(r: github::Response, remaining: u64) -> github::Response {
        let r = with(r, "x-ratelimit-remaining", &remaining.to_string());
        let r = with(r, "x-ratelimit-limit", "5000");
        with(r, "x-ratelimit-reset", &(NOW + 1800).to_string())
    }

    /// A fixture GitHub: installation 77 with o/alpha and o/beta, both
    /// private, alpha with one queued run holding one queued job.
    fn github(token: &str) -> FixtureForge {
        let mut f = FixtureForge::new();
        f.on(
            Method::Get,
            &format!("/app/installations/{INST}"),
            json(200, j!({"id": INST, "repository_selection": "selected"})),
        );
        f.on(
            Method::Post,
            &format!("/app/installations/{INST}/access_tokens"),
            json(
                201,
                j!({"token": token, "expires_at": "2027-01-15T09:00:00Z",
                    "permissions": {"actions": "read", "metadata": "read"},
                    "repository_selection": "selected"}),
            ),
        );
        f.on(
            Method::Get,
            "/installation/repositories?per_page=100&page=1",
            rate(
                json(
                    200,
                    j!({"total_count": 2, "repositories": [{"full_name": "o/alpha"}, {"full_name": "o/beta"}]}),
                ),
                4900,
            ),
        );
        for repo in ["o/alpha", "o/beta"] {
            f.on(
                Method::Get,
                &format!("/repos/{repo}"),
                rate(json(200, j!({"private": true})), 4900),
            );
            f.on(
                Method::Get,
                &format!("/repos/{repo}/actions/runs?status=in_progress&per_page=100"),
                rate(
                    with(
                        json(200, j!({"total_count": 0, "workflow_runs": []})),
                        "etag",
                        "\"ip\"",
                    ),
                    4900,
                ),
            );
        }
        f.on(
            Method::Get,
            "/repos/o/beta/actions/runs?status=queued&per_page=100",
            rate(
                with(
                    json(200, j!({"total_count": 0, "workflow_runs": []})),
                    "etag",
                    "\"bq\"",
                ),
                4900,
            ),
        );
        f.on(
            Method::Get,
            "/repos/o/alpha/actions/runs?status=queued&per_page=100",
            rate(
                with(
                    json(
                        200,
                        j!({"total_count": 1, "workflow_runs": [{
                            "id": 500, "name": "CI", "path": ".github/workflows/ci.yml",
                            "head_branch": "main", "run_number": 12, "status": "queued",
                            "updated_at": "2027-01-15T07:59:00Z", "event": "push"}]}),
                    ),
                    "etag",
                    "\"aq\"",
                ),
                4900,
            ),
        );
        f.on(
            Method::Get,
            "/repos/o/alpha/actions/runs/500/jobs?filter=latest&per_page=100",
            rate(
                with(
                    json(
                        200,
                        j!({"total_count": 1, "jobs": [{
                            "id": 9001, "run_id": 500, "status": "queued",
                            "labels": ["self-hosted", "linux"],
                            "created_at": "2027-01-15T07:59:00Z", "name": "build"}]}),
                    ),
                    "etag",
                    "\"j500\"",
                ),
                4900,
            ),
        );
        f
    }

    struct Run {
        code: u8,
        log: String,
    }

    fn tick_at(cfg: &GhaConfig, dir: &Path, f: &mut FixtureForge, now: u64) -> Run {
        let mut buf = Vec::new();
        let code = {
            let mut log = Log { out: &mut buf };
            poll_once(cfg, dir, &|| Ok(test_creds()), f, now, &mut log)
        };
        Run {
            code,
            log: String::from_utf8(buf).unwrap(),
        }
    }

    fn snap(dir: &Path) -> Snapshot {
        Snapshot::load(dir).unwrap().unwrap()
    }

    #[test]
    fn a_tick_files_a_shadow_ticket_for_the_queued_job() {
        let dir = tempfile::tempdir().unwrap();
        let mut f = github("tok-a");
        let r = tick_at(&cfg(""), dir.path(), &mut f, NOW);
        assert_eq!(r.code, EXIT_OK, "{}", r.log);
        let s = snap(dir.path());
        let a = &s.repos["o/alpha"];
        assert!(a.served);
        assert_eq!(a.tickets.len(), 1);
        assert_eq!(a.tickets[0].for_job, 9001);
        assert!(matches!(
            a.last_actions[0],
            Action::FileTicket { job_id: 9001, .. }
        ));
        assert_eq!(a.summary.matching_jobs, 1);
        assert_eq!(s.tick.outcome, Outcome::Ok);
        assert_eq!(s.budget.remaining, Some(4900));
        assert!(
            r.log.contains("shadow FileTicket o/alpha job 9001"),
            "{}",
            r.log
        );
        // The poll token went only to installation endpoints; the JWT only to App ones.
        for c in &f.calls {
            let app = c.path.starts_with("/app/");
            assert_eq!(c.kind == github::AuthKind::Jwt, app, "{}", c.path);
        }
        // A second tick with nothing new keeps the one ticket.
        let r = tick_at(&cfg(""), dir.path(), &mut f, NOW + 30);
        assert_eq!(r.code, EXIT_OK, "{}", r.log);
        assert_eq!(snap(dir.path()).repos["o/alpha"].tickets.len(), 1);
    }

    #[test]
    fn the_poll_token_asks_for_the_configured_repositories_and_read_permissions() {
        let dir = tempfile::tempdir().unwrap();
        let mut f = github("tok-b");
        tick_at(&cfg(""), dir.path(), &mut f, NOW);
        let mints: Vec<_> = f
            .calls
            .iter()
            .filter(|c| c.path.ends_with("/access_tokens"))
            .collect();
        assert_eq!(mints.len(), 1);
        let body = mints[0].body.as_ref().unwrap();
        assert_eq!(body["repositories"], j!(["alpha", "beta"]));
        assert_eq!(
            body["permissions"],
            j!({"actions": "read", "metadata": "read"})
        );
        assert!(body["permissions"].get("administration").is_none());
        assert_eq!(mints[0].kind, github::AuthKind::Jwt);
        assert_eq!(mints[0].method, Method::Post);
        assert_eq!(
            snap(dir.path()).installation.unwrap().poll_permissions["actions"],
            "read"
        );
    }

    #[test]
    fn a_wider_grant_than_requested_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let mut f = github("tok-c");
        f.set(
            Method::Post,
            &format!("/app/installations/{INST}/access_tokens"),
            json(201, j!({"token": "tok-c", "permissions": {"actions": "read", "administration": "write"}})),
        );
        let r = tick_at(&cfg(""), dir.path(), &mut f, NOW);
        assert_eq!(r.code, EXIT_CONFIG);
        assert!(
            !f.paths()
                .iter()
                .any(|p| p.starts_with("/repos/") || p.starts_with("/installation/"))
        );
    }

    #[test]
    fn a_scope_mismatch_exits_78_and_makes_no_further_calls() {
        for listed in [
            j!([{"full_name": "o/alpha"}, {"full_name": "o/beta"}, {"full_name": "o/public-thing"}]),
            j!([{"full_name": "o/alpha"}]),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let mut f = github("tok-d");
            let n = listed.as_array().unwrap().len();
            f.set(
                Method::Get,
                "/installation/repositories?per_page=100&page=1",
                json(200, j!({"total_count": n, "repositories": listed})),
            );
            let r = tick_at(&cfg(""), dir.path(), &mut f, NOW);
            assert_eq!(r.code, EXIT_CONFIG, "{}", r.log);
            assert!(r.log.contains("Acting on nothing"), "{}", r.log);
            assert_eq!(
                f.calls.last().unwrap().path,
                "/installation/repositories?per_page=100&page=1",
                "a call followed the scope check"
            );
            assert_eq!(snap(dir.path()).tick.outcome, Outcome::ScopeMismatch);
            assert!(
                snap(dir.path())
                    .repos
                    .values()
                    .all(|r| r.tickets.is_empty())
            );
            // The next timer firing inside the interval makes no request and
            // keeps the exit 78 visible.
            let n = f.calls.len();
            let r = tick_at(&cfg(""), dir.path(), &mut f, NOW + 30);
            assert_eq!(r.code, EXIT_CONFIG, "{}", r.log);
            assert_eq!(f.calls.len(), n);
        }
        // An installation over all repositories is refused before any token.
        let dir = tempfile::tempdir().unwrap();
        let mut f = github("tok-e");
        f.set(
            Method::Get,
            &format!("/app/installations/{INST}"),
            json(200, j!({"id": INST, "repository_selection": "all"})),
        );
        let r = tick_at(&cfg(""), dir.path(), &mut f, NOW);
        assert_eq!(r.code, EXIT_CONFIG);
        assert_eq!(f.calls.len(), 1);
    }

    #[test]
    fn discovery_needs_one_installation_for_every_repository() {
        let no_id = GhaConfig::parse(
            "[[repo]]\nname = \"o/alpha\"\nlabels = [\"self-hosted\"]\n\
             [[repo]]\nname = \"o/beta\"\nlabels = [\"self-hosted\"]\n",
            Path::new("gha.toml"),
        )
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let mut f = github("tok-f");
        f.on(
            Method::Get,
            "/repos/o/alpha/installation",
            json(200, j!({"id": INST, "repository_selection": "selected"})),
        );
        f.on(
            Method::Get,
            "/repos/o/beta/installation",
            json(200, j!({"id": INST, "repository_selection": "selected"})),
        );
        let r = tick_at(&no_id, dir.path(), &mut f, NOW);
        assert_eq!(r.code, EXIT_OK, "{}", r.log);
        let dir = tempfile::tempdir().unwrap();
        let mut f = github("tok-g");
        f.on(
            Method::Get,
            "/repos/o/alpha/installation",
            json(200, j!({"id": INST, "repository_selection": "selected"})),
        );
        f.on(
            Method::Get,
            "/repos/o/beta/installation",
            json(200, j!({"id": 78, "repository_selection": "selected"})),
        );
        let r = tick_at(&no_id, dir.path(), &mut f, NOW);
        assert_eq!(r.code, EXIT_CONFIG, "{}", r.log);
        assert!(!f.paths().iter().any(|p| p.ends_with("/access_tokens")));
    }

    #[test]
    fn below_the_reserve_no_request_until_the_reset() {
        let dir = tempfile::tempdir().unwrap();
        let mut s = Snapshot::default();
        s.budget.remaining = Some(900);
        s.budget.limit = Some(5000);
        s.budget.reset_at = Some(NOW + 600);
        s.save(dir.path(), NOW).unwrap();
        let mut f = github("tok-h");
        let r = tick_at(&cfg(""), dir.path(), &mut f, NOW + 10);
        assert_eq!(r.code, EXIT_OK);
        assert!(f.calls.is_empty(), "{:?}", f.paths());
        assert_eq!(snap(dir.path()).tick.outcome, Outcome::Held);
        assert!(r.log.contains("reserve"), "{}", r.log);
        // After the reset it polls again.
        let r = tick_at(&cfg(""), dir.path(), &mut f, NOW + 600);
        assert_eq!(r.code, EXIT_OK, "{}", r.log);
        assert!(!f.calls.is_empty());
        assert_eq!(snap(dir.path()).tick.outcome, Outcome::Ok);
    }

    #[test]
    fn polling_stops_mid_tick_at_the_reserve() {
        let dir = tempfile::tempdir().unwrap();
        let mut f = github("tok-i");
        // alpha's visibility answer reports the reserve crossed.
        f.set(
            Method::Get,
            "/repos/o/alpha",
            rate(json(200, j!({"private": true})), 999),
        );
        let r = tick_at(&cfg(""), dir.path(), &mut f, NOW);
        assert_eq!(r.code, EXIT_OK, "{}", r.log);
        assert!(
            !f.paths()
                .iter()
                .any(|p| p.contains("/actions/") || p == "/repos/o/beta"),
            "{:?}",
            f.paths()
        );
        assert!(snap(dir.path()).tick.message.contains("budget stop"));
    }

    #[test]
    fn an_unchanged_tick_moves_the_interval_to_120_s() {
        // Both the 304 case and the same-body case, with nothing queued.
        for not_modified in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let mut f = github("tok-j");
            f.set(
                Method::Get,
                "/repos/o/alpha/actions/runs?status=queued&per_page=100",
                with(
                    json(200, j!({"total_count": 0, "workflow_runs": []})),
                    "etag",
                    "\"aq0\"",
                ),
            );
            let r = tick_at(&cfg(""), dir.path(), &mut f, NOW);
            assert_eq!(r.code, EXIT_OK, "{}", r.log);
            // The first tick saw new lists: active cadence.
            assert_eq!(
                snap(dir.path()).budget.interval_secs,
                budget::ACTIVE_INTERVAL_SECS
            );
            if not_modified {
                for path in [
                    "/repos/o/alpha/actions/runs?status=queued&per_page=100",
                    "/repos/o/alpha/actions/runs?status=in_progress&per_page=100",
                    "/repos/o/beta/actions/runs?status=queued&per_page=100",
                    "/repos/o/beta/actions/runs?status=in_progress&per_page=100",
                ] {
                    f.set(
                        Method::Get,
                        path,
                        github::Response {
                            status: 304,
                            ..Default::default()
                        },
                    );
                }
            }
            let r = tick_at(&cfg(""), dir.path(), &mut f, NOW + 30);
            assert_eq!(r.code, EXIT_OK, "{}", r.log);
            let s = snap(dir.path());
            assert!(!s.tick.changed && !s.tick.active, "{:?}", s.tick);
            assert_eq!(
                s.budget.interval_secs,
                budget::IDLE_INTERVAL_SECS,
                "304: {not_modified}"
            );
            if not_modified {
                assert_eq!(s.tick.not_modified, 4);
                // The conditional requests carried the stored ETags.
                let etags: Vec<_> = f
                    .calls
                    .iter()
                    .rev()
                    .take(6)
                    .filter_map(|c| c.if_none_match.clone())
                    .collect();
                assert!(etags.contains(&"\"aq0\"".to_string()), "{etags:?}");
            }
            // The next timer firing 30 s later makes no request.
            let before = f.calls.len();
            let r = tick_at(&cfg(""), dir.path(), &mut f, NOW + 60);
            assert_eq!(r.code, EXIT_OK);
            assert_eq!(f.calls.len(), before);
            // 120 s after the last tick it polls.
            tick_at(&cfg(""), dir.path(), &mut f, NOW + 150);
            assert!(f.calls.len() > before);
        }
    }

    #[test]
    fn a_403_with_retry_after_backs_off() {
        let dir = tempfile::tempdir().unwrap();
        let mut f = github("tok-k");
        f.set(
            Method::Get,
            "/repos/o/alpha",
            with(
                json(
                    403,
                    j!({"message": "You have exceeded a secondary rate limit"}),
                ),
                "retry-after",
                "300",
            ),
        );
        let r = tick_at(&cfg(""), dir.path(), &mut f, NOW);
        assert_eq!(r.code, EXIT_OK, "{}", r.log);
        assert_eq!(snap(dir.path()).budget.backoff_until, Some(NOW + 300));
        let before = f.calls.len();
        tick_at(&cfg(""), dir.path(), &mut f, NOW + 200);
        assert_eq!(
            f.calls.len(),
            before,
            "a request went out during the back-off"
        );
        tick_at(&cfg(""), dir.path(), &mut f, NOW + 300);
        assert!(f.calls.len() > before);
    }

    #[test]
    fn visibility_decides_per_repository() {
        // Unreadable answers skip the repository this tick only.
        for (status, body) in [
            (404, j!({"message": "Not Found"})),
            (502, j!({})),
            (200, j!({"private": null})),
            (200, j!({"private": "true"})),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let mut f = github("tok-l");
            f.set(Method::Get, "/repos/o/alpha", json(status, body.clone()));
            let r = tick_at(&cfg(""), dir.path(), &mut f, NOW);
            assert_eq!(r.code, EXIT_OK, "{status} {body}: {}", r.log);
            assert!(r.log.contains("UNREADABLE"));
            let s = snap(dir.path());
            assert!(!s.repos["o/alpha"].served && s.repos["o/beta"].served);
            assert!(!f.paths().iter().any(|p| p.starts_with("/repos/o/alpha/")));
            assert!(!Refusals::new(dir.path()).path("o/alpha").exists());
            // The next tick reads it again and serves it.
            f.set(
                Method::Get,
                "/repos/o/alpha",
                json(200, j!({"private": true})),
            );
            let r = tick_at(&cfg(""), dir.path(), &mut f, NOW + 30);
            assert_eq!(r.code, EXIT_OK, "{}", r.log);
            assert!(snap(dir.path()).repos["o/alpha"].served);
        }
    }

    #[test]
    fn a_repository_flipped_to_public_is_refused_for_good() {
        let dir = tempfile::tempdir().unwrap();
        let mut f = github("tok-m");
        let r = tick_at(&cfg(""), dir.path(), &mut f, NOW);
        assert_eq!(r.code, EXIT_OK);
        assert!(snap(dir.path()).repos["o/alpha"].served);
        // It flips to public: refused on the next tick, loudly, with exit 78,
        // and its waiting tickets are no longer counted (it is not served).
        f.set(
            Method::Get,
            "/repos/o/alpha",
            json(200, j!({"private": false})),
        );
        let n = f.calls.len();
        let r = tick_at(&cfg(""), dir.path(), &mut f, NOW + 30);
        assert_eq!(r.code, EXIT_CONFIG);
        assert!(
            r.log.contains("REFUSING o/alpha") && r.log.contains("PERMANENT"),
            "{}",
            r.log
        );
        assert!(
            !f.paths()[n..]
                .iter()
                .any(|p| p.starts_with("/repos/o/alpha/"))
        );
        let s = snap(dir.path());
        assert!(!s.repos["o/alpha"].served && s.repos["o/beta"].served);
        assert_eq!(s.tick.outcome, Outcome::Refused);
        // Even reading private again, it stays refused until the file goes.
        f.set(
            Method::Get,
            "/repos/o/alpha",
            json(200, j!({"private": true})),
        );
        // A timer firing inside the interval makes no request and still exits 78.
        let n = f.calls.len();
        let r = tick_at(&cfg(""), dir.path(), &mut f, NOW + 60);
        assert_eq!(r.code, EXIT_CONFIG);
        assert_eq!(f.calls.len(), n);
        let r = tick_at(&cfg(""), dir.path(), &mut f, NOW + 160);
        assert_eq!(r.code, EXIT_CONFIG);
        assert!(f.calls.len() > n);
        assert!(
            !f.paths()[n..]
                .iter()
                .any(|p| p.starts_with("/repos/o/alpha"))
        );
        std::fs::remove_file(Refusals::new(dir.path()).path("o/alpha")).unwrap();
        let r = tick_at(&cfg(""), dir.path(), &mut f, NOW + 300);
        assert_eq!(r.code, EXIT_OK, "{}", r.log);
        assert!(snap(dir.path()).repos["o/alpha"].served);
    }

    #[test]
    fn a_job_leaving_the_queue_cancels_the_shadow_ticket() {
        let dir = tempfile::tempdir().unwrap();
        let mut f = github("tok-n");
        tick_at(&cfg(""), dir.path(), &mut f, NOW);
        assert_eq!(snap(dir.path()).repos["o/alpha"].tickets.len(), 1);
        // A persistent runner took the job: the run is in progress now.
        f.set(
            Method::Get,
            "/repos/o/alpha/actions/runs?status=queued&per_page=100",
            json(200, j!({"total_count": 0, "workflow_runs": []})),
        );
        f.set(
            Method::Get,
            "/repos/o/alpha/actions/runs?status=in_progress&per_page=100",
            json(
                200,
                j!({"total_count": 1, "workflow_runs": [{
                    "id": 500, "name": "CI", "head_branch": "main", "run_number": 12,
                    "status": "in_progress", "updated_at": "2027-01-15T08:00:10Z"}]}),
            ),
        );
        f.set(
            Method::Get,
            "/repos/o/alpha/actions/runs/500/jobs?filter=latest&per_page=100",
            json(
                200,
                j!({"total_count": 1, "jobs": [{
                    "id": 9001, "run_id": 500, "status": "in_progress", "labels": ["self-hosted", "linux"],
                    "created_at": "2027-01-15T07:59:00Z", "name": "build", "runner_name": "hpr-local-1"}]}),
            ),
        );
        let r = tick_at(&cfg(""), dir.path(), &mut f, NOW + 30);
        assert!(
            r.log.contains("shadow CancelTicket o/alpha shadow-9001-"),
            "{}",
            r.log
        );
        let s = snap(dir.path());
        assert!(s.repos["o/alpha"].tickets.is_empty());
        assert_eq!(s.repos["o/alpha"].summary.in_progress_jobs, 1);
        assert!(s.tick.active);
    }

    #[test]
    fn live_mode_is_refused_by_this_build() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("gha.toml");
        std::fs::write(
            &path,
            "[[repo]]\nname = \"o/a\"\nlabels = [\"self-hosted\"]\nmode = \"live\"\n",
        )
        .unwrap();
        let env = |k: &str| match k {
            "HOME" => Some(dir.path().as_os_str().to_owned()),
            _ => None,
        };
        let mut buf = Vec::new();
        let code = run_poll(true, Some(path), &env, &mut Log { out: &mut buf });
        assert_eq!(code, EXIT_CONFIG);
        assert!(String::from_utf8(buf).unwrap().contains("live executor"));
        let mut buf = Vec::new();
        assert_eq!(
            run_poll(false, None, &env, &mut Log { out: &mut buf }),
            EXIT_USAGE
        );
    }

    #[test]
    fn missing_credentials_exit_78_without_a_request() {
        let dir = tempfile::tempdir().unwrap();
        let mut f = github("tok-o");
        let mut buf = Vec::new();
        let code = poll_once(
            &cfg(""),
            dir.path(),
            &|| Err(CredError("BLUT_GHA_APP_ID is not set".into())),
            &mut f,
            NOW,
            &mut Log { out: &mut buf },
        );
        assert_eq!(code, EXIT_CONFIG);
        assert!(f.calls.is_empty());
        assert_eq!(snap(dir.path()).tick.outcome, Outcome::ConfigError);
        // A tick that made no request starts no cadence: once the
        // credentials are there, the next timer firing polls.
        let r = tick_at(&cfg(""), dir.path(), &mut f, NOW + 5);
        assert_eq!(r.code, EXIT_OK, "{}", r.log);
        assert!(!f.calls.is_empty());
    }

    #[test]
    fn no_credential_reaches_the_snapshot_or_the_log() {
        let dir = tempfile::tempdir().unwrap();
        let token = format!("ghs_{}", github::sha256_hex(&NOW.to_le_bytes()));
        let mut f = github(&token);
        let r = tick_at(&cfg(""), dir.path(), &mut f, NOW);
        assert_eq!(r.code, EXIT_OK, "{}", r.log);
        let jwts: BTreeSet<String> = f
            .calls
            .iter()
            .filter(|c| c.kind == github::AuthKind::Jwt)
            .map(|c| c.bearer.clone())
            .collect();
        assert!(!jwts.is_empty());
        let mut secrets: Vec<String> = jwts.into_iter().collect();
        secrets.push(token.clone());
        secrets.push(auth::tests::test_key_b64());
        secrets.extend(
            auth::tests::test_key_pem()
                .lines()
                .filter(|l| !l.starts_with("-----"))
                .map(str::to_string),
        );
        let snapshot = std::fs::read_to_string(dir.path().join(state::SNAPSHOT_FILE)).unwrap();
        for s in &secrets {
            assert!(
                !snapshot.contains(s.as_str()),
                "the snapshot holds a credential"
            );
            assert!(!r.log.contains(s.as_str()), "the log holds a credential");
        }
        let status = render_status(&snap(dir.path()), dir.path());
        assert!(!secrets.iter().any(|s| status.contains(s.as_str())));
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn children_get_only_the_allowed_environment() {
        let parent = |k: &str| match k {
            "PATH" => Some(OsString::from("/usr/bin:/bin")),
            "HOME" => Some(OsString::from("/home/u")),
            "BLUT_GHA_APP_KEY_B64" => Some(OsString::from("c2VjcmV0")),
            "BLUT_GHA_APP_ID" => Some(OsString::from("1")),
            "GH_TOKEN" => Some(OsString::from("x")),
            _ => None,
        };
        let out = child_command(OsStr::new("/usr/bin/env"), &parent)
            .output()
            .unwrap();
        let text = String::from_utf8(out.stdout).unwrap();
        let names: BTreeSet<&str> = text.lines().filter_map(|l| l.split('=').next()).collect();
        assert_eq!(names, BTreeSet::from(["PATH", "HOME"]), "{text}");
    }
}
