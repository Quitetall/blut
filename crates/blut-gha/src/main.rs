// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut-gha` (#140): just-in-time GitHub Actions runners for private
//! repositories, admitted through the local queue. Each tick decides which
//! runner tickets the queue should hold. A repository in `mode = "shadow"`
//! only records the decisions in the snapshot; one in `mode = "live"` has
//! them carried out (`ticket.rs`): tickets filed as `blut run` drivers in
//! ci.slice, withdrawn with `blut cancel`, runs cancelled and dead runners
//! reaped with narrow tokens, and admitted runners (`blut-gha runner`,
//! `runner.rs`) handed a just-in-time config.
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
//! 5. live repositories: where each ticket's blut job is, and the reaper's
//!    runner list when due (an `administration:write` token);
//! 6. reconcile; shadow repositories record the decisions, live ones act
//!    on them; jitconfigs for admitted runners.
//!
//! A runner's admission marker starts the poll unit early: such a tick
//! skips the interval and only serves the markers.
//!
//! `blut-gha status` prints the snapshot and makes no API calls.
//! `blut-gha runner` is a ticket's node (see `runner.rs`).
//!
//! Exit codes: 0 done (including a held or skipped tick), 2 usage, 70 an
//! internal error, 75 a transient failure, 78 a configuration problem, a
//! scope mismatch or a refused repository (EX_CONFIG: stays down and visible).

mod auth;
mod budget;
mod config;
mod github;
mod reconcile;
mod runner;
mod state;
mod ticket;
mod visibility;

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{OsStr, OsString};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use clap::{Parser, Subcommand};

use crate::auth::{AppCredentials, CredError, Purpose, Secret};
use crate::budget::{Gate, WaitReason};
use crate::config::{GhaConfig, Mode, RepoConfig};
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
    about = "Just-in-time GitHub Actions runners for private repositories, admitted through the BLUT queue"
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
    /// A ticket's node, started by blut once admitted: take a slot, ask the
    /// poller for a just-in-time config, run the agent. Holds no credential.
    #[command(hide = true)]
    Runner {
        /// `owner/repo`.
        #[arg(long)]
        repo: String,
        /// The ticket id.
        #[arg(long)]
        ticket: String,
        /// The slot directories' parent: slot N's agent is `<work-root>/N`.
        #[arg(long)]
        work_root: PathBuf,
        /// How many slots.
        #[arg(long, default_value_t = 1)]
        slots: u32,
        /// Runners register as `<prefix>-<slot>`.
        #[arg(long)]
        runner_prefix: String,
        /// `env` (ACTIONS_RUNNER_INPUT_JITCONFIG) or `arg` (run.sh --jitconfig).
        #[arg(long, default_value = "env", value_parser = ["env", "arg"])]
        jitconfig_via: String,
        /// run.sh's longest life, in seconds.
        #[arg(long, default_value_t = config::DEFAULT_MAX_JOB_SECS)]
        max_job_secs: u64,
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
        Cmd::Runner {
            repo,
            ticket,
            work_root,
            slots,
            runner_prefix,
            jitconfig_via,
            max_job_secs,
        } => {
            let args = runner::RunnerArgs {
                repo,
                ticket,
                work_root,
                slots,
                runner_prefix,
                jitconfig_via: if jitconfig_via == "arg" {
                    config::JitconfigVia::Arg
                } else {
                    config::JitconfigVia::Env
                },
                max_job_secs,
            };
            runner::run(
                &args,
                &env,
                runner::Timing::default(),
                state::now_unix(),
                &mut log,
            )
        }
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
    let host = if cfg.any_live() {
        match ticket::Host::from_env(env, &dir) {
            Ok(h) => Some(h),
            Err(e) => {
                log.line(e);
                return EXIT_CONFIG;
            }
        }
    } else {
        None
    };
    let creds = || AppCredentials::from_env(env);
    poll_once(
        &cfg,
        &dir,
        &creds,
        &mut forge,
        host.as_ref(),
        state::now_unix(),
        log,
    )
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
    host: Option<&ticket::Host>,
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
    let gate = snap.budget.gate(now, reserve);
    // An admitted runner waits for its jitconfig: between polls (or below
    // the reserve, which mints may use) its marker is served on its own.
    if let (Gate::Wait { why, .. }, Some(host)) = (gate, host)
        && why != WaitReason::Backoff
    {
        let markers = ticket::pending_markers(cfg, host, &snap.repos);
        if !markers.is_empty() {
            let requests = marker_pass(cfg, &markers, creds, forge, host, now, &mut snap, log);
            if requests > 0
                && let Err(e) = snap.save(dir, now)
            {
                log.line(format!(
                    "cannot write the snapshot in {}: {e}",
                    dir.display()
                ));
                return EXIT_TEMPFAIL;
            }
        }
    }
    let (mut report, requests, not_modified) = match gate {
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
        Gate::Go => tick(cfg, dir, creds, forge, host, now, &mut snap, log),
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

/// Serve admission markers only, between polls. Returns the requests made.
#[allow(clippy::too_many_arguments)]
fn marker_pass<F: Forge + ?Sized>(
    cfg: &GhaConfig,
    markers: &[(RepoConfig, ticket::Admitted)],
    creds: &dyn Fn() -> Result<AppCredentials, CredError>,
    forge: &mut F,
    host: &ticket::Host,
    now: u64,
    snap: &mut Snapshot,
    log: &mut Log<'_>,
) -> u32 {
    let Some(inst) = cfg
        .app
        .installation_id
        .or(snap.installation.as_ref().map(|i| i.id))
    else {
        // The next full tick discovers the installation and serves them.
        return 0;
    };
    let jwt = match creds().and_then(|c| c.jwt(now)) {
        Ok(j) => j,
        Err(e) => {
            log.line(&e.0);
            return 0;
        }
    };
    let mut gh = GitHub::new(forge, &mut snap.budget, cfg.budget.reserve, now);
    let mut api = ticket::LiveApi::new(cfg, &jwt, inst);
    if let Err(e) = ticket::serve_markers(markers, host, &mut api, &mut gh, log) {
        log.line(format!("serving admitted runners: {e}"));
    }
    gh.requests
}

/// The requesting part of a tick. Returns the report and the request counts.
#[allow(clippy::too_many_arguments)]
fn tick<F: Forge + ?Sized>(
    cfg: &GhaConfig,
    dir: &Path,
    creds: &dyn Fn() -> Result<AppCredentials, CredError>,
    forge: &mut F,
    host: Option<&ticket::Host>,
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
        host,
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
    host: Option<&ticket::Host>,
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

    // Live repositories: where their tickets are, and their runners when the
    // reaper is due.
    let mut live = host.map(|_| ticket::LiveState::load(dir, log));
    let mut api = ticket::LiveApi::new(cfg, jwt, inst.id);
    let mut runners: BTreeMap<String, Vec<reconcile::RunnerObs>> = BTreeMap::new();
    if let (Some(host), Some(live)) = (host, live.as_mut()) {
        for rc in observed.iter().filter(|rc| rc.mode == Mode::Live) {
            let st = repos.get_mut(&rc.name).expect("observed repos have state");
            ticket::refresh(rc, st, live, host, now, log);
            if !ticket::reap_due(live, rc, now) {
                continue;
            }
            let listed = api
                .admin(gh)
                .and_then(|token| gh.runners(token, &rc.name, None));
            match listed {
                Ok(list) => {
                    runners.insert(rc.name.clone(), ticket::runner_obs(rc, list));
                    let lr = live.repos.entry(rc.name.clone()).or_default();
                    lr.last_reap_at = Some(now);
                    lr.reap_due = false;
                }
                Err(e) => {
                    log.line(format!("{}: listing runners for the reaper: {e}", rc.name));
                    notes.push(format!("{} runners unread: {e}", rc.name));
                    code = code.max(Report::from_api(&e, "").code);
                }
            }
        }
    } else if cfg.any_live() {
        // poll_once's callers build a Host whenever a repository is live.
        log.line("live repositories but no live host; treating them as shadow");
    }

    // Decide. Shadow repositories keep the decisions; live ones act on them.
    let obs = Observation {
        now,
        repos: observed
            .iter()
            .map(|rc| observation_of(rc, &repos[&rc.name], runners.remove(&rc.name)))
            .collect(),
    };
    let actions = reconcile::reconcile(&obs);
    let mut pending = ticket::Pending::default();
    for rc in &observed {
        let st = repos.get_mut(&rc.name).expect("observed repos have state");
        let mine: Vec<Action> = actions
            .iter()
            .filter(|a| action_repo(a) == rc.name)
            .cloned()
            .collect();
        match (rc.mode, host, live.as_mut()) {
            (Mode::Live, Some(host), Some(live)) => {
                ticket::execute(rc, st, live, host, &mine, now, log, &mut pending);
            }
            _ => {
                for a in &mine {
                    log.line(format!("shadow {}", describe_action(a)));
                }
                apply_shadow(st, &mine, now);
            }
        }
        st.recount(&rc.label_set());
    }
    if pending.launch_failed {
        notes.push("a ticket's driver did not start".into());
        code = code.max(EXIT_TEMPFAIL);
    }
    if let (Some(host), Some(live)) = (host, live.as_ref()) {
        let mut api_err = None;
        if let Err(e) = ticket::cancel_runs(&pending.cancel_runs, &mut api, gh, repos, log) {
            api_err = Some(e);
        }
        if let Err(e) = ticket::reap(&pending.reaps, &mut api, gh, log) {
            api_err = Some(e);
        }
        let markers = ticket::pending_markers(cfg, host, repos);
        if let Err(e) = ticket::serve_markers(&markers, host, &mut api, gh, log) {
            api_err = Some(e);
        }
        if let Some(e) = api_err {
            log.line(format!("live actions: {e}"));
            notes.push(format!("live actions: {e}"));
            code = code.max(Report::from_api(&e, "").code);
        }
        if let Err(e) = live.save(dir) {
            log.line(format!(
                "cannot write {}: {e}",
                dir.join(ticket::LIVE_FILE).display()
            ));
            code = code.max(EXIT_TEMPFAIL);
        }
    }
    drop(api);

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

fn observation_of(
    rc: &RepoConfig,
    st: &RepoState,
    runners: Option<Vec<reconcile::RunnerObs>>,
) -> RepoObservation {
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
        // Listed with administration access, for live repositories when the
        // reaper is due.
        runners,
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
        if r.mode == config::Mode::Live {
            for t in &r.tickets {
                line(format!(
                    "  ticket {} for job {}: {:?}{}",
                    t.id,
                    t.for_job,
                    t.state,
                    t.runner_name
                        .as_deref()
                        .map(|n| format!(" as {n}"))
                        .unwrap_or_default()
                ));
            }
        }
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
mod tests;
