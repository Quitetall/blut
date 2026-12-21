// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Body of the crate root's `tests` module: see its declaration at the end of main.rs.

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
        poll_once(cfg, dir, &|| Ok(test_creds()), f, None, now, &mut log)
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
        json(
            201,
            j!({"token": "tok-c", "permissions": {"actions": "read", "administration": "write"}}),
        ),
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
fn live_mode_needs_a_user_session() {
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
    assert!(String::from_utf8(buf).unwrap().contains("XDG_RUNTIME_DIR"));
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
        None,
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

// ── live mode (S4-gha-live) ─────────────────────────────────────────

/// A fixture GitHub whose token mints grant exactly what was asked, with
/// a token per purpose (`tok-poll`, `tok-admin`, `tok-cancel`), and
/// whose generate-jitconfig answers `JIT-SECRET-<n>`.
struct Live {
    f: FixtureForge,
}

impl Forge for Live {
    fn send(
        &mut self,
        req: &github::Request<'_>,
    ) -> Result<github::Response, github::TransportError> {
        let resp = self.f.send(req);
        if req.path.ends_with("/access_tokens") {
            let body: serde_json::Value =
                serde_json::from_slice(req.body.as_deref().unwrap_or(b"{}")).unwrap();
            let perms = body["permissions"].clone();
            let name = if perms.get("administration").is_some() {
                "tok-admin"
            } else if perms["actions"] == "write" {
                "tok-cancel"
            } else {
                "tok-poll"
            };
            return Ok(json(
                201,
                j!({"token": name, "expires_at": "2027-01-15T09:00:00Z", "permissions": perms}),
            ));
        }
        resp
    }
}

const LIVE_CFG: &str = "[app]\ninstallation_id = 77\n\
    [[repo]]\nname = \"o/alpha\"\nlabels = [\"self-hosted\", \"linux\"]\nslots = 2\nmode = \"live\"\n\
    needs = { ram = \"16G\" }\non_blut_cancel = \"ON_USER\"\non_supersede = \"ON_SUP\"\n\
    [[repo]]\nname = \"o/beta\"\nlabels = [\"self-hosted\"]\n";

fn live_cfg(on_user: &str, on_sup: &str) -> GhaConfig {
    GhaConfig::parse(
        &LIVE_CFG
            .replace("ON_USER", on_user)
            .replace("ON_SUP", on_sup),
        Path::new("gha.toml"),
    )
    .unwrap()
}

fn live_github() -> Live {
    let mut f = github("unused");
    f.on(
        Method::Get,
        "/repos/o/alpha/actions/runners?per_page=100",
        json(200, j!({"total_count": 0, "runners": []})),
    );
    f.on(
        Method::Post,
        "/repos/o/alpha/actions/runners/generate-jitconfig",
        json(
            201,
            j!({"runner": {"id": 31}, "encoded_jit_config": "JIT-SECRET-1"}),
        ),
    );
    f.on(
        Method::Post,
        "/repos/o/alpha/actions/runs/500/cancel",
        json(202, j!({})),
    );
    Live { f }
}

struct LiveWorld {
    _tmp: tempfile::TempDir,
    root: PathBuf,
    host: ticket::Host,
}

impl LiveWorld {
    fn new() -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().to_path_buf();
        let host = ticket::tests::test_host(&root);
        Self {
            _tmp: tmp,
            root,
            host,
        }
    }

    fn dir(&self) -> PathBuf {
        self.host.state_dir.clone()
    }

    fn tick(&self, cfg: &GhaConfig, f: &mut Live, now: u64) -> Run {
        let mut buf = Vec::new();
        let code = {
            let mut log = Log { out: &mut buf };
            poll_once(
                cfg,
                &self.dir(),
                &|| Ok(test_creds()),
                f,
                Some(&self.host),
                now,
                &mut log,
            )
        };
        Run {
            code,
            log: String::from_utf8(buf).unwrap(),
        }
    }

    fn tickets(&self) -> Vec<TicketObs> {
        snap(&self.dir()).repos["o/alpha"].tickets.clone()
    }

    fn systemd_runs(&self) -> Vec<String> {
        ticket::tests::calls(&self.root)
            .lines()
            .filter(|l| l.starts_with("argv: systemd-run"))
            .map(str::to_string)
            .collect()
    }
}

fn posts(f: &Live, suffix: &str) -> Vec<github::fixture::Call> {
    f.f.calls
        .iter()
        .filter(|c| c.path.ends_with(suffix))
        .cloned()
        .collect()
}

#[test]
#[cfg(target_os = "linux")]
fn a_live_tick_files_the_ticket_as_a_ci_slice_driver() {
    let w = LiveWorld::new();
    let mut f = live_github();
    let r = w.tick(&live_cfg("leave", "cancel-run"), &mut f, NOW);
    assert_eq!(r.code, EXIT_OK, "{}", r.log);
    let runs = w.systemd_runs();
    assert_eq!(runs.len(), 1, "{runs:?}");
    let argv = &runs[0];
    let t = &w.tickets()[0];
    assert!(t.id.starts_with("blut-gha-alpha-9001-"), "{t:?}");
    for want in [
        "--user --collect --slice=ci.slice".to_string(),
        format!("--unit={}", t.id),
        "run --class ci --pool gha-alpha --wait 23h --project github.com/o/alpha".into(),
        "--supersede github.com/o/alpha:CI@refs/heads/main --supersede-ref refs/heads/main --generation 12".into(),
    ] {
        assert!(argv.contains(&want), "{want} not in {argv}");
    }
    // The driver's environment: only the child variables.
    let calls = ticket::tests::calls(&w.root);
    assert!(!calls.contains("BLUT_GHA_"), "{calls}");
    // The ticket file: private, no secret, the runner node.
    let ticket_file = w
        .dir()
        .join(ticket::TICKETS_DIR)
        .join(format!("{}.toml", t.id));
    use std::os::unix::fs::PermissionsExt as _;
    assert_eq!(
        std::fs::metadata(&ticket_file)
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
    assert!(argv.ends_with(ticket_file.to_str().unwrap()));
    // No jitconfig before admission; beta (shadow) started nothing.
    assert!(posts(&f, "/generate-jitconfig").is_empty());
    assert!(!calls.contains("beta"));
    // The next tick, nothing admitted yet: still one ticket, no new driver.
    let r = w.tick(&live_cfg("leave", "cancel-run"), &mut f, NOW + 30);
    assert_eq!(r.code, EXIT_OK, "{}", r.log);
    assert_eq!(w.systemd_runs().len(), 1);
    assert_eq!(w.tickets().len(), 1);
}

#[test]
#[cfg(target_os = "linux")]
fn an_admitted_runner_gets_a_jitconfig_minted_with_an_admin_token() {
    let w = LiveWorld::new();
    let mut f = live_github();
    let cfg = live_cfg("leave", "cancel-run");
    w.tick(&cfg, &mut f, NOW);
    let id = w.tickets()[0].id.clone();
    ticket::tests::job_dir_at(&w.host, &id, "job-1", "running", Some(NOW));
    ticket::tests::admit(&w.host, "o/alpha", &id, "alpha-local-1", 1, NOW + 2);
    let before = f.f.calls.len();
    // The marker's poll unit fires between polls: only the marker is served.
    let r = w.tick(&cfg, &mut f, NOW + 3);
    assert_eq!(r.code, EXIT_OK, "{}", r.log);
    let new: Vec<_> = f.f.calls[before..].to_vec();
    let mint = new
        .iter()
        .find(|c| c.path.ends_with("/access_tokens"))
        .expect("an admin token was minted");
    assert_eq!(
        mint.body.as_ref().unwrap()["permissions"],
        j!({"administration": "write"})
    );
    let jit = new
        .iter()
        .find(|c| c.path.ends_with("/generate-jitconfig"))
        .expect("a jitconfig was minted");
    assert_eq!(jit.bearer, "tok-admin");
    assert_eq!(
        jit.body.as_ref().unwrap(),
        &j!({"name": "alpha-local-1", "runner_group_id": 1,
             "labels": ["self-hosted", "linux"], "work_folder": "_work"})
    );
    assert!(
        !new.iter().any(|c| c.path.contains("/actions/runs")),
        "the marker pass polled"
    );
    let cfg_file = w.host.marker_dir(&id).join(ticket::JITCONFIG_FILE);
    use std::os::unix::fs::PermissionsExt as _;
    assert_eq!(
        std::fs::metadata(&cfg_file).unwrap().permissions().mode() & 0o777,
        0o600
    );
    assert_eq!(std::fs::read_to_string(&cfg_file).unwrap(), "JIT-SECRET-1");
    // Minted once: the runner took the file, and the next pass mints none.
    std::fs::remove_file(&cfg_file).unwrap();
    let n = posts(&f, "/generate-jitconfig").len();
    w.tick(&cfg, &mut f, NOW + 30);
    assert_eq!(posts(&f, "/generate-jitconfig").len(), n);
    assert_eq!(w.tickets()[0].state, TicketState::Starting);
    assert_eq!(w.tickets()[0].runner_name.as_deref(), Some("alpha-local-1"));
    // No credential in any file, the log, or a child's argv and env.
    let mut text = r.log.clone();
    for (p, b) in walk(&w.root) {
        if p == cfg_file {
            continue;
        }
        text.push_str(&String::from_utf8_lossy(&b));
    }
    for secret in ["JIT-SECRET-1", "tok-admin", "tok-poll"] {
        assert!(!text.contains(secret), "{secret} leaked");
    }
}

fn walk(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let p = e.path();
        if p.is_dir() {
            out.extend(walk(&p));
        } else if let Ok(b) = std::fs::read(&p) {
            out.push((p, b));
        }
    }
    out
}

#[test]
#[cfg(target_os = "linux")]
fn a_409_deletes_the_stale_registration_and_retries() {
    let w = LiveWorld::new();
    let mut f = live_github();
    let path = "/repos/o/alpha/actions/runners/generate-jitconfig";
    f.f.set(
        Method::Post,
        path,
        json(409, j!({"message": "Already exists"})),
    );
    f.f.on(
        Method::Post,
        path,
        json(
            201,
            j!({"runner": {"id": 32}, "encoded_jit_config": "JIT-SECRET-2"}),
        ),
    );
    f.f.on(
        Method::Get,
        "/repos/o/alpha/actions/runners?per_page=100&name=alpha-local-1",
        json(
            200,
            j!({"total_count": 1, "runners": [
            {"id": 7, "name": "alpha-local-1", "status": "offline", "busy": false}]}),
        ),
    );
    f.f.on(
        Method::Delete,
        "/repos/o/alpha/actions/runners/7",
        github::Response {
            status: 204,
            ..Default::default()
        },
    );
    let cfg = live_cfg("leave", "cancel-run");
    w.tick(&cfg, &mut f, NOW);
    let id = w.tickets()[0].id.clone();
    ticket::tests::job_dir_at(&w.host, &id, "job-1", "running", Some(NOW));
    ticket::tests::admit(&w.host, "o/alpha", &id, "alpha-local-1", 1, NOW + 2);
    let r = w.tick(&cfg, &mut f, NOW + 3);
    assert_eq!(r.code, EXIT_OK, "{}", r.log);
    let order: Vec<String> =
        f.f.calls
            .iter()
            .filter(|c| c.path.contains("/actions/runners"))
            .map(|c| format!("{:?} {}", c.method, c.path))
            .collect();
    let tail: Vec<&str> = order
        .iter()
        .rev()
        .take(4)
        .rev()
        .map(String::as_str)
        .collect();
    assert_eq!(
        tail,
        [
            "Post /repos/o/alpha/actions/runners/generate-jitconfig",
            "Get /repos/o/alpha/actions/runners?per_page=100&name=alpha-local-1",
            "Delete /repos/o/alpha/actions/runners/7",
            "Post /repos/o/alpha/actions/runners/generate-jitconfig",
        ],
        "{order:?}"
    );
    let cfg_file = w.host.marker_dir(&id).join(ticket::JITCONFIG_FILE);
    assert_eq!(std::fs::read_to_string(cfg_file).unwrap(), "JIT-SECRET-2");
}

/// File a ticket, then end its blut job with `state` and `origin`.
fn end_ticket(
    w: &LiveWorld,
    f: &mut Live,
    cfg: &GhaConfig,
    state: &str,
    origin: Option<&str>,
) -> String {
    let r = w.tick(cfg, f, NOW);
    assert_eq!(r.code, EXIT_OK, "{}", r.log);
    let id = w.tickets()[0].id.clone();
    let d = ticket::tests::job_dir_at(&w.host, &id, "job-1", state, Some(NOW + 10));
    if let Some(o) = origin {
        std::fs::write(d.join(blut_types::sched::CANCEL_ORIGIN_FILE), o).unwrap();
        // Keep the directory's mtime in the fixture's clock.
        let t = std::time::UNIX_EPOCH + std::time::Duration::from_secs(NOW + 10);
        std::fs::File::open(&d).unwrap().set_modified(t).unwrap();
    }
    id
}

#[test]
#[cfg(target_os = "linux")]
fn a_driver_ended_by_sigterm_is_reticketed_and_the_run_is_never_cancelled() {
    // Cancelled with no cancel_origin.json: a logout, a shutdown, a crash.
    for on in ["cancel-run", "leave"] {
        let w = LiveWorld::new();
        let mut f = live_github();
        let cfg = live_cfg(on, on);
        let first = end_ticket(&w, &mut f, &cfg, "cancelled", None);
        // A restart: a fresh process, the same state directory.
        let r = w.tick(&cfg, &mut f, NOW + 30);
        assert_eq!(r.code, EXIT_OK, "{}", r.log);
        assert!(r.log.contains("ended: Signal"), "{}", r.log);
        let runs = w.systemd_runs();
        assert_eq!(runs.len(), 2, "not re-ticketed: {runs:?}");
        let t = &w.tickets()[0];
        assert_ne!(t.id, first);
        assert_eq!(t.for_job, 9001);
        assert!(posts(&f, "/cancel").is_empty(), "a run was cancelled");
    }
    // The same after a reboot: the job dir says running, from another boot.
    let w = LiveWorld::new();
    let mut f = live_github();
    let cfg = live_cfg("cancel-run", "cancel-run");
    let id = end_ticket(&w, &mut f, &cfg, "running", None);
    std::fs::write(
        w.host.jobs_dir.join("job-1/launch.json"),
        "{\"boot_id\": \"boot-old\"}",
    )
    .unwrap();
    let _ = id;
    w.tick(&cfg, &mut f, NOW + 30);
    assert_eq!(w.systemd_runs().len(), 2);
    assert!(posts(&f, "/cancel").is_empty());
}

#[test]
#[cfg(target_os = "linux")]
fn a_users_cancel_is_never_reticketed_and_cancels_the_run_once_with_cancel_run() {
    for (on, want_cancels) in [("cancel-run", 1), ("leave", 0)] {
        let w = LiveWorld::new();
        let mut f = live_github();
        let cfg = live_cfg(on, "leave");
        end_ticket(
            &w,
            &mut f,
            &cfg,
            "cancelled",
            Some(r#"{"origin":"user","by":"me@host"}"#),
        );
        for k in 1..=3 {
            let r = w.tick(&cfg, &mut f, NOW + 30 * k);
            assert_eq!(r.code, EXIT_OK, "{}", r.log);
        }
        let cancels = posts(&f, "/actions/runs/500/cancel");
        assert_eq!(cancels.len(), want_cancels, "{on}");
        if let Some(c) = cancels.first() {
            assert_eq!(c.bearer, "tok-cancel");
        }
        assert_eq!(w.systemd_runs().len(), 1, "{on}: re-ticketed");
        assert!(w.tickets().is_empty());
    }
}

#[test]
#[cfg(target_os = "linux")]
fn a_superseded_ticket_is_never_reticketed_and_cancels_once_only_with_cancel_run() {
    for (on, want_cancels) in [("cancel-run", 1), ("leave", 0)] {
        let w = LiveWorld::new();
        let mut f = live_github();
        let cfg = live_cfg("leave", on);
        end_ticket(
            &w,
            &mut f,
            &cfg,
            "cancelled",
            Some(r#"{"origin":"supersede","by_job":"job-2"}"#),
        );
        for k in 1..=3 {
            w.tick(&cfg, &mut f, NOW + 30 * k);
        }
        assert_eq!(
            posts(&f, "/actions/runs/500/cancel").len(),
            want_cancels,
            "{on}"
        );
        assert_eq!(w.systemd_runs().len(), 1, "{on}: re-ticketed");
    }
}

#[test]
#[cfg(target_os = "linux")]
fn a_job_leaving_the_queue_withdraws_the_live_ticket() {
    let w = LiveWorld::new();
    let mut f = live_github();
    let cfg = live_cfg("leave", "cancel-run");
    w.tick(&cfg, &mut f, NOW);
    let id = w.tickets()[0].id.clone();
    ticket::tests::job_dir_at(&w.host, &id, "job-1", "queued", Some(NOW));
    // Cancelled on GitHub: the run leaves both lists.
    f.f.set(
        Method::Get,
        "/repos/o/alpha/actions/runs?status=queued&per_page=100",
        json(200, j!({"total_count": 0, "workflow_runs": []})),
    );
    let r = w.tick(&cfg, &mut f, NOW + 30);
    assert!(
        r.log.contains(&format!("CancelTicket o/alpha {id}")),
        "{}",
        r.log
    );
    assert!(ticket::tests::calls(&w.root).contains("argv: blut cancel job-1"));
    assert!(w.tickets().is_empty());
    assert!(
        !w.dir()
            .join(ticket::TICKETS_DIR)
            .join(format!("{id}.toml"))
            .exists()
    );
    assert!(posts(&f, "/cancel").is_empty());
}

#[test]
#[cfg(target_os = "linux")]
fn the_reaper_deletes_only_offline_idle_runners_of_ours_without_a_ticket() {
    let w = LiveWorld::new();
    let mut f = live_github();
    f.f.set(
        Method::Get,
        "/repos/o/alpha/actions/runners?per_page=100",
        json(
            200,
            j!({"total_count": 6, "runners": [
            {"id": 1, "name": "alpha-local-1", "status": "offline", "busy": false},
            {"id": 2, "name": "alpha-local-2", "status": "online", "busy": false},
            {"id": 3, "name": "alpha-local-3", "status": "offline", "busy": true},
            {"id": 4, "name": "hpr-local-1", "status": "offline", "busy": false},
            {"id": 5, "name": "alpha-local-x", "status": "offline", "busy": false},
            {"id": 6, "name": "alpha-local-4", "status": "offline", "busy": false}]}),
        ),
    );
    for id in [1, 6] {
        f.f.on(
            Method::Delete,
            &format!("/repos/o/alpha/actions/runners/{id}"),
            github::Response {
                status: 204,
                ..Default::default()
            },
        );
    }
    let cfg = live_cfg("leave", "cancel-run");
    w.tick(&cfg, &mut f, NOW);
    // A live ticket holds alpha-local-4.
    let id = w.tickets()[0].id.clone();
    ticket::tests::job_dir_at(&w.host, &id, "job-1", "running", Some(NOW));
    ticket::tests::admit(&w.host, "o/alpha", &id, "alpha-local-4", 4, NOW + 1);
    // First tick reaped 1 and 6 (no ticket held 6 yet).
    let deleted: Vec<String> =
        f.f.calls
            .iter()
            .filter(|c| c.method == Method::Delete)
            .map(|c| c.path.clone())
            .collect();
    assert_eq!(
        deleted,
        [
            "/repos/o/alpha/actions/runners/1",
            "/repos/o/alpha/actions/runners/6"
        ]
    );
    // Due again later: the held runner is left alone.
    let n = f.f.calls.len();
    w.tick(&cfg, &mut f, NOW + ticket::REAP_INTERVAL_SECS + 30);
    let deleted: Vec<String> = f.f.calls[n..]
        .iter()
        .filter(|c| c.method == Method::Delete)
        .map(|c| c.path.clone())
        .collect();
    assert_eq!(deleted, ["/repos/o/alpha/actions/runners/1"]);
    // Shadow repositories are never listed.
    assert!(
        !f.f.paths()
            .iter()
            .any(|p| p.starts_with("/repos/o/beta/actions/runners"))
    );
}
