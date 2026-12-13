# SPDX-License-Identifier: AGPL-3.0-or-later
"""The blender's scenarios (docs/BLENDER.md). Each is registered with its
name, tier and invariant; ``drive_*`` runs blut and returns observations,
``check_*`` turns them into checks and never touches the host."""

from __future__ import annotations

import fcntl
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from blender import BASE_BROKER, BOOT, Sandbox, blender_units, check, scenario

CLASS_RANK = {"interactive": 0, "ci": 1, "batch": 2}
JOB_LINE = re.compile(r"^job\s+(\S+)\s*$", re.M)


# ── shared observation helpers ──────────────────────────────────────────


def job_of(sb: Sandbox, name: str) -> str | None:
    """The job id a launch printed (``job    <id>``)."""
    m = JOB_LINE.search(sb.log(name))
    return m.group(1) if m else None


def ledger_obs(sb: Sandbox) -> dict:
    """The admission dir as data: entries, events and the lock's state."""
    events, bad = sb.events()
    tmp = []
    for sub in ("tickets", "leases"):
        d = sb.admission / sub
        if d.is_dir():
            tmp += [p.name for p in d.iterdir() if p.name.endswith(".tmp")]
    return {
        "tickets": [e.get("job_id", e.get("_unparseable")) for e in sb.entries("tickets")],
        "leases": [e.get("job_id", e.get("_unparseable")) for e in sb.entries("leases")],
        "events": events,
        "bad_event_lines": bad,
        "tmp_files": tmp,
        "lock_free": lock_free(sb.admission / "ledger.lock", within=5.0),
    }


def lock_free(path: Path, within: float) -> bool:
    """Whether ``path`` can be flocked within ``within`` seconds."""
    if not path.exists():
        return True
    deadline = time.monotonic() + within
    with open(path, "a") as f:
        while True:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(f, fcntl.LOCK_UN)
                return True
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    return False
                time.sleep(0.02)


STATELESS_GRACE_S = 60  # jobs::STATELESS_GRACE


def job_files(sb: Sandbox, job: str) -> str:
    """What a job directory holds, for a failure's detail."""
    d = sb.jobs_dir / job
    names = sorted(p.name for p in d.iterdir()) if d.is_dir() else []
    return f"state={sb.job_state(job)} files={','.join(names)}"


def live_jobs(status: dict | None) -> list[str]:
    if not status:
        return []
    return [j["job_id"] for j in status.get("jobs", []) if j.get("state") in ("running", "queued", "paused")]


def ledger_checks(obs: dict, expect_empty: bool = True) -> list:
    """The ledger invariants every scenario ends with."""
    out = [
        check("ledger.lock is free at the end", obs["lock_free"]),
        check("events.jsonl parses line by line", not obs["bad_event_lines"],
              f"{len(obs['bad_event_lines'])} bad line(s): {obs['bad_event_lines'][:2]}"),
        check("no temp entry files are left", not obs["tmp_files"], ", ".join(obs["tmp_files"][:5])),
    ]
    if expect_empty:
        out.append(check("no ticket or lease is left", not obs["tickets"] and not obs["leases"],
                         f"tickets={obs['tickets'][:5]} leases={obs['leases'][:5]}"))
    return out


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = min(len(s) - 1, max(0, int(round(q / 100 * (len(s) - 1)))))
    return s[k]


class LockProbe(threading.Thread):
    """Takes ``ledger.lock`` every few milliseconds and records how long each
    take waited: an upper bound on how long any holder kept it. Between
    takes it also notes every ticket it sees (job -> enqueued_ms, when first
    seen, whether an earlier layer held it), which the order check needs:
    an admit record's ``waited_ms`` counts from the node's start, not from
    when its ticket was filed."""

    def __init__(self, admission: Path):
        super().__init__(daemon=True)
        self.path = admission / "ledger.lock"
        self.tickets_dir = admission / "tickets"
        self.waits_ms: list[float] = []
        self.tickets: dict[str, dict] = {}
        self.stop = threading.Event()

    def note_tickets(self) -> None:
        try:
            names = os.listdir(self.tickets_dir)
        except OSError:
            return
        now_ms = int(time.time() * 1000)
        for name in names:
            if not name.endswith(".json") or name.startswith("."):
                continue
            try:
                e = json.loads((self.tickets_dir / name).read_text())
            except (OSError, ValueError):
                continue
            job = e.get("job_id")
            needs = e.get("needs") or {}
            seen = self.tickets.setdefault(job, {
                "enqueued_ms": e.get("enqueued_ms"), "seen_ms": now_ms, "last_ms": now_ms, "held": False,
                "class": e.get("class"), "cpu_millis": needs.get("cpu_millis", 0),
                "pools": needs.get("pools") or {}})
            seen["held"] = seen["held"] or bool(e.get("holds"))
            seen["last_ms"] = now_ms

    def run(self) -> None:
        n = 0
        while not self.stop.is_set():
            if self.path.exists():
                with open(self.path, "a") as f:
                    t0 = time.monotonic()
                    fcntl.flock(f, fcntl.LOCK_EX)
                    self.waits_ms.append((time.monotonic() - t0) * 1000)
                    fcntl.flock(f, fcntl.LOCK_UN)
            n += 1
            if n % 3 == 0:
                self.note_tickets()
            time.sleep(0.01)


def kill_group(child: subprocess.Popen, sig: int = signal.SIGKILL) -> None:
    try:
        os.killpg(child.pid, sig)
    except OSError:
        pass
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


# ── 1. kill -9 ──────────────────────────────────────────────────────────


def check_kill9(obs: dict) -> list:
    out = [
        check("a waiting submitter's ticket is reaped", obs["waiter_ticket_reaped"]),
        check("an admitted job's lease is freed at its driver's death", obs["lease_freed"]),
        check("the next job is admitted within one poll of the kill",
              obs["next_admit_s"] is not None and obs["next_admit_s"] <= obs["poll_bound_s"],
              f"{obs['next_admit_s']} s (bound {obs['poll_bound_s']} s)"),
        check("killing blut mid-admission leaves the queue working", obs["after_storm_admitted"]),
        check("killed jobs do not show as live", not obs["live_after"], f"live: {obs['live_after']}"),
        check("no killed job reads running for good with no driver on record (#243)",
              not obs.get("running_without_driver"), f"{obs.get('running_without_driver')}"),
    ]
    if "units_seen" in obs:
        out.append(check("the admitted job runs in its own blut-cmd-blender-* unit",
                         any(u.startswith("blut-cmd-blender-a-") for u in obs["units_seen"]),
                         ", ".join(obs["units_seen"])))
    if "units_left" in obs:
        out.append(check("no blender unit is left behind", not obs["units_left"], ", ".join(obs["units_left"])))
    return out + ledger_checks(obs["ledger"])


def drive_kill9(sb: Sandbox) -> dict:
    obs: dict = {"poll_bound_s": 3.5}
    wait = ("--class", "batch", "--wait", "120s")
    a = sb.launch("a", *wait, "--needs", "cpu=4")
    if not sb.wait_for(lambda: sb.started("a"), 60):
        raise RuntimeError(f"a never started: {sb.log('a')[-400:]}")
    if sb.tier == "host":
        obs["units_seen"] = blender_units()
    b = sb.launch("b", *wait, "--needs", "cpu=4")
    c = sb.launch("c", *wait, "--needs", "cpu=4")
    sb.wait_for(lambda: len(sb.entries("tickets")) >= 2, 30)
    job_b = job_of(sb, "b")
    kill_group(b)
    obs["waiter_ticket_reaped"] = sb.wait_for(
        lambda: job_b not in [e.get("job_id") for e in sb.entries("tickets")], 15)
    # The admitted job: kill its driver only, as the OOM killer would.
    job_a = job_of(sb, "a")
    t0 = time.monotonic()
    os.kill(a.pid, signal.SIGKILL)
    a.wait(timeout=10)
    if sb.tier == "host":
        # A unit outlives its driver and keeps its lease while it runs (by
        # design); end the command so the unit, and the lease, can go.
        sb.release("a")
    admitted = sb.wait_for(lambda: sb.started("c"), 30, every=0.02)
    obs["next_admit_s"] = round(time.monotonic() - t0, 3) if admitted else None
    obs["lease_freed"] = sb.wait_for(
        lambda: job_a not in [e.get("job_id") for e in sb.entries("leases")], 10)
    sb.release("a")
    # blut itself, mid-admission: kill launches at random points of their
    # first second, many of them inside ledger.lock.
    rng = random.Random(7)
    for i in range(12):
        k = sb.launch(f"k{i}", *wait, "--needs", "cpu=1")
        time.sleep(rng.uniform(0.0, 0.4))
        kill_group(k)
    sb.release("c")
    sb.wait_exit(c, 60)
    z = sb.launch("z", *wait, "--needs", "cpu=4", script="true")
    obs["after_storm_admitted"] = sb.wait_exit(z, 60) == 0
    sb.blut_run("queue", "gc")
    live = live_jobs(sb.queue_status())
    # A launch killed after it made its job directory but before it wrote
    # the state file reads running for jobs::STATELESS_GRACE (60 s, #193):
    # by design, since a live launch is inside that window too. Wait the
    # grace out for those, and only those, then look again.
    stateless = [j for j in live if sb.job_state(j) is None]
    obs["live_within_grace"] = stateless
    if stateless:
        newest = max((sb.jobs_dir / j).stat().st_mtime for j in stateless)
        time.sleep(max(0.0, newest + STATELESS_GRACE_S + 2 - time.time()))
        live = live_jobs(sb.queue_status())
    # #243: state written, driver not yet recorded when the kill landed
    obs["running_without_driver"] = [f"{j} ({job_files(sb, j)})" for j in live
                                     if sb.job_state(j) == "running"
                                     and not (sb.jobs_dir / j / "driver").exists()
                                     and not (sb.jobs_dir / j / "pid").exists()]
    obs["live_after"] = [f"{j} ({job_files(sb, j)})" for j in live
                         if f"{j} ({job_files(sb, j)})" not in obs["running_without_driver"]]
    if sb.tier == "host":
        sb.wait_for(lambda: not blender_units(), 20)
        obs["units_left"] = blender_units()
    obs["ledger"] = ledger_obs(sb)
    obs["metrics"] = {"next_admit_s": obs["next_admit_s"], "live_within_grace": len(obs["live_within_grace"])}
    return obs


INV_KILL9 = ("kill -9 of a waiting submitter, an admitted job's driver and blut mid-admission: "
             "leases and tickets are reaped, the ledger stays parseable, the next job is admitted "
             "within one poll, and nothing shows live")
scenario("kill9", "ci", INV_KILL9, check_kill9)(drive_kill9)
scenario("kill9-units", "host", INV_KILL9 + "; no unit is left behind", check_kill9,
         needs=("systemd-run", "systemctl"))(drive_kill9)


# ── 2. 100 concurrent submitters ───────────────────────────────────────


def check_contention(obs: dict) -> list:
    subs = obs["submitters"]
    hung = [s["name"] for s in subs if s["exit"] is None]
    no_job = [s["name"] for s in subs if s["exit"] is not None and not s["job"]]
    jobs = [s["job"] for s in subs if s["job"]]
    dup_jobs = sorted({j for j in jobs if jobs.count(j) > 1})
    ran_twice = [s["name"] for s in subs if s["runs"] > 1]
    unexplained = [s["name"] for s in subs if s["exit"] is not None and s["outcome"] == "unexplained"]
    admits = [e for e in obs["ledger"]["events"] if e.get("event") == "admit"]
    admit_jobs = [e["job_id"] for e in admits]
    dup_admits = sorted({j for j in admit_jobs if admit_jobs.count(j) > 1})
    p99 = obs["lock_wait_p99_ms"]
    return [
        check("no deadlock: every submitter exits", not hung, f"hung: {hung[:5]}"),
        check("no lost job: every submitter got a job id", not no_job, f"{no_job[:5]}"),
        check("no duplicated job id", not dup_jobs, f"{dup_jobs[:5]}"),
        check("no node admitted twice", not dup_admits, f"{dup_admits[:5]}"),
        check("no command ran twice", not ran_twice, f"{ran_twice[:5]}"),
        check("every job ends admitted or refused with a reason", not unexplained, f"{unexplained[:5]}"),
        check("ledger.lock waits stay bounded (p99 < 2 s, max < 15 s)",
              p99 < 2000 and obs["lock_wait_max_ms"] < 15000,
              f"p99 {p99:.1f} ms, max {obs['lock_wait_max_ms']:.1f} ms"),
        check("admission order follows the policy (class, then arrival)", not obs["order_violations"],
              f"{obs['order_violations'][:3]}"),
    ] + ledger_checks(obs["ledger"])


def order_violations(events: list[dict], tickets: dict, capacity: dict, aging_ms: int = 300_000,
                     stats: dict | None = None) -> list[str]:
    """Admissions that broke the policy order. Each waiting process decides
    for its own ticket when it polls, so a lower-ranked X admitted before a
    higher-ranked Y is fine as long as Y still fits: the violation is an X
    admitted while the tickets that outrank it (better class, or the same
    class and filed earlier; one rank better per ``aging_ms`` waited) were
    waiting without an earlier layer's hold and no longer fit beside what
    was in use, X included (conservative backfill reserves them).

    ``events`` are events.jsonl records (admit grants, releases); ``tickets``
    maps job -> what LockProbe saw of its ticket (first and last seen, so a
    withdrawn ticket stops counting); ``capacity`` is
    {"cpu_millis": N, "pools": {name: slots}}."""
    admits = [e for e in events if e.get("event") == "admit"]
    released = {e["lease_id"]: e["at_ms"] for e in events if e.get("event") == "release" and "lease_id" in e}
    admitted_at = {e["job_id"]: e["at_ms"] for e in admits}
    out = []
    for x in admits:
        ax = x["at_ms"]
        tx = tickets.get(x["job_id"], {})
        rx = CLASS_RANK.get(x.get("class"), 9)
        ex = tx.get("enqueued_ms") or (ax - x.get("waited_ms", 0))
        eff_x = rx - (ax - ex) // aging_ms
        used_cpu, used_pools = 0, {}
        for e in admits:
            if e["at_ms"] <= ax and released.get(e.get("lease_id"), ax + 1) > ax:
                g = e.get("grant") or {}
                used_cpu += g.get("cpu_millis", 0)
                for name, n in (g.get("pools") or {}).items():
                    used_pools[name] = used_pools.get(name, 0) + n
        ahead = []
        for jy, ty in tickets.items():
            if jy == x["job_id"] or ty["held"] or ty["seen_ms"] + 50 >= ax:
                continue
            # still waiting after X's decision: admitted later, and its
            # ticket still on disk then (a withdrawn ticket reserves nothing)
            if admitted_at.get(jy, ax + 10**12) <= ax + 50 or ty.get("last_ms", 0) <= ax + 50:
                continue
            ry = CLASS_RANK.get(ty.get("class"), 9)
            ey = ty.get("enqueued_ms") or ty["seen_ms"]
            eff_y = ry - (ax - ey) // aging_ms
            if eff_y < eff_x or (eff_y == eff_x and ey < ex):
                ahead.append((jy, ty))
        if not ahead:
            continue
        if stats is not None:
            stats["admits_with_tickets_ahead"] = stats.get("admits_with_tickets_ahead", 0) + 1
        cpu = used_cpu + sum(t["cpu_millis"] for _, t in ahead)
        over = cpu > capacity["cpu_millis"]
        for name, slots in capacity.get("pools", {}).items():
            if used_pools.get(name, 0) + sum(t["pools"].get(name, 0) for _, t in ahead) > slots:
                # only a violation if X itself took a slot of that pool
                over = over or bool((x.get("grant") or {}).get("pools", {}).get(name))
        if over:
            out.append(f"{x['job_id']} (rank {rx}, admitted {ax}, cpu in use {used_cpu}) passed "
                       f"{len(ahead)} waiting ticket(s) that no longer fit: "
                       + ", ".join(f"{j} (rank {CLASS_RANK.get(t.get('class'))}, filed {t.get('enqueued_ms')}, "
                                   f"seen {t['seen_ms']}, admitted {admitted_at.get(j)})" for j, t in ahead[:3]))
    return out


def drive_contention(sb: Sandbox) -> dict:
    sb.write_broker(BASE_BROKER + "\n[queue.supersede]\nmode = \"enforce\"\nprotect = [\"refs/heads/main\"]\n")
    probe = LockProbe(sb.admission)
    probe.start()
    rng = random.Random(100)
    classes = ["interactive", "ci", "batch"]
    subs = []
    gens: dict[str, int] = {}
    for i in range(100):
        name = f"s{i:03d}"
        cls = classes[i % 3]
        flags = ["--class", cls, "--wait", "180s"]
        pool = i % 4 == 0
        flags += ["--needs", "cpu=1"] + (["--pool", "lic"] if pool else [])
        tag = None
        if i % 5 == 1:  # a fifth share one supersede key, in rising generations
            gens["k"] = gens.get("k", 0) + 1
            tag = gens["k"]
            flags += ["--supersede", "blender:wf@refs/pull/1", "--supersede-ref", "refs/pull/1",
                      "--generation", str(tag)]
        script = f"echo x >> '{sb.work}/{name}.runs'; sleep {rng.uniform(0.05, 0.3):.2f}"
        child = sb.launch(name, *flags, script=script)
        subs.append({"name": name, "class": cls, "pool": pool, "gen": tag, "child": child})
    deadline = time.monotonic() + 300
    for s in subs:
        s["exit"] = sb.wait_exit(s["child"], max(0.1, deadline - time.monotonic()))
    probe.stop.set()
    probe.join(timeout=5)
    needs_of = {}
    for s in subs:
        s["job"] = job_of(sb, s["name"])
        runs = sb.work / f"{s['name']}.runs"
        s["runs"] = len(runs.read_text().splitlines()) if runs.exists() else 0
        state = sb.job_state(s["job"]) if s["job"] else None
        origin = (sb.jobs_dir / s["job"] / "cancel_origin.json") if s["job"] else None
        log = sb.log(s["name"])
        if s["exit"] == 0 and s["runs"] == 1 and state == "done":
            s["outcome"] = "admitted"
        elif state == "cancelled" and origin is not None and origin.exists():
            s["outcome"] = "superseded"
        elif s["exit"] not in (0, None) and "host ledger: superseded:" in log:
            # refused by its own poll before the superseder's cancel (#233)
            s["outcome"] = "superseded_refused"
        elif s["exit"] in (2, 75) and log.strip():
            s["outcome"] = "refused"
        else:
            s["outcome"] = "unexplained"
            s["detail"] = f"exit={s['exit']} state={state} runs={s['runs']} log={log[-300:]!r}"
        if s["job"]:
            needs_of[s["job"]] = ("pool" if s["pool"] else "cpu")
        del s["child"]
    ledger = ledger_obs(sb)
    admits = [e for e in ledger["events"] if e.get("event") == "admit"]
    outcomes: dict[str, int] = {}
    for s in subs:
        outcomes[s["outcome"]] = outcomes.get(s["outcome"], 0) + 1
    order_stats: dict = {}
    obs = {
        "submitters": subs,
        "ledger": ledger,
        "lock_wait_p99_ms": percentile(probe.waits_ms, 99),
        "lock_wait_max_ms": max(probe.waits_ms, default=0.0),
        "order_violations": order_violations(ledger["events"], probe.tickets,
                                              {"cpu_millis": 4000, "pools": {"lic": 2}}, stats=order_stats),
    }
    obs["metrics"] = {
        "outcomes": outcomes,
        "lock_wait_p50_ms": round(percentile(probe.waits_ms, 50), 2),
        "lock_wait_p99_ms": round(obs["lock_wait_p99_ms"], 2),
        "lock_wait_max_ms": round(obs["lock_wait_max_ms"], 2),
        "lock_samples": len(probe.waits_ms),
        "tickets_seen": len(probe.tickets),
        "admits_with_tickets_ahead": order_stats.get("admits_with_tickets_ahead", 0),
        "unexplained": [s.get("detail") for s in subs if s["outcome"] == "unexplained"][:5],
    }
    return obs


scenario("contention", "ci",
         "100 concurrent submitters of mixed classes and pools, a fifth on one supersede key: no "
         "deadlock, no lost or duplicated job, every job admitted or refused with a reason, "
         "ledger.lock waits bounded (p99 reported), order by class then arrival",
         check_contention)(drive_contention)


# ── 3. cancel and supersede storms ─────────────────────────────────────


def check_storms(obs: dict) -> list:
    subs = obs["submitters"]
    hung = [s["name"] for s in subs if s["exit"] is None]
    admitted_jobs = {e["job_id"] for e in obs["ledger"]["events"] if e.get("event") == "admit"}
    ran_unadmitted = [s["name"] for s in subs if s["started"] and s["job"] not in admitted_jobs]
    still_live = [s["name"] for s in subs if s["state"] in ("running", None) and s["exit"] is not None]
    cancelled_ran_on = [s["name"] for s in subs if s["cancelled_at"] is not None and s["finished_normally"]]
    newest = obs["newest_superseded"]
    return [
        check("every launch exits", not hung, f"{hung[:5]}"),
        check("no command runs without an admit record", not ran_unadmitted, f"{ran_unadmitted[:5]}"),
        check("every job ends in a terminal state", not still_live, f"{still_live[:5]}"),
        check("a job cancelled while it held its node does not finish its command",
              not cancelled_ran_on, f"{cancelled_ran_on[:5]}"),
        check("the newest generation is never superseded", not newest, f"{newest}"),
        check("blut cancel answers during the storm", obs["cancel_errors"] == 0,
              f"{obs['cancel_errors']} cancel call(s) failed: {obs['cancel_error_sample']}"),
    ] + ledger_checks(obs["ledger"])


def drive_storms(sb: Sandbox) -> dict:
    sb.write_broker(BASE_BROKER + "\n[queue.supersede]\nmode = \"enforce\"\nprotect = [\"refs/heads/main\"]\n")
    rng = random.Random(3)
    subs = []
    for i in range(40):
        name = f"t{i:02d}"
        flags = ["--class", "ci", "--wait", "120s", "--needs", "cpu=1"]
        gen = None
        if i % 2 == 0:
            gen = i // 2 + 1
            flags += ["--supersede", "blender:storm@refs/pull/9", "--supersede-ref", "refs/pull/9",
                      "--generation", str(gen)]
        subs.append({"name": name, "gen": gen, "child": sb.launch(name, *flags, script=sb.hold_script(name, 30)),
                     "cancelled_at": None})
        time.sleep(rng.uniform(0.0, 0.05))
    errors, sample = 0, ""
    # Cancel every third launch at a random moment while the queue churns.
    for s in subs[1::3]:
        sb.wait_for(lambda: job_of(sb, s["name"]) is not None, 20)
        job = job_of(sb, s["name"])
        time.sleep(rng.uniform(0.0, 0.2))
        if job:
            r = sb.blut_run("cancel", job, timeout=60)
            if r.returncode != 0 and "finished" not in (r.stdout + r.stderr):
                errors += 1
                sample = sample or (r.stdout + r.stderr)[-300:]
            s["cancelled_at"] = time.time()
        # let a few held jobs finish between cancels
        for t in subs:
            if t["cancelled_at"] is None and sb.started(t["name"]) and rng.random() < 0.3:
                sb.release(t["name"])
    sb.release("all")
    for s in subs:
        s["exit"] = sb.wait_exit(s["child"], 90)
        del s["child"]
        s["job"] = job_of(sb, s["name"])
        s["state"] = sb.job_state(s["job"]) if s["job"] else None
        s["started"] = sb.started(s["name"])
        s["finished_normally"] = (sb.work / f"{s['name']}.done").exists() and s["state"] == "done"
    gens = [s for s in subs if s["gen"] is not None and s["cancelled_at"] is None]
    newest = max(gens, key=lambda s: s["gen"]) if gens else None
    newest_superseded = []
    if newest and newest["job"]:
        origin = sb.jobs_dir / newest["job"] / "cancel_origin.json"
        if origin.exists() and "supersede" in origin.read_text():
            newest_superseded = [newest["name"]]
    sb.blut_run("queue", "gc")
    states: dict[str, int] = {}
    for s in subs:
        states[str(s["state"])] = states.get(str(s["state"]), 0) + 1
    return {"submitters": subs, "cancel_errors": errors, "cancel_error_sample": sample,
            "newest_superseded": newest_superseded, "ledger": ledger_obs(sb),
            "metrics": {"states": states}}


scenario("storms", "ci",
         "cancel and supersede storms while jobs are admitted: every launch exits, nothing runs "
         "unadmitted, every job ends terminal, the newest generation survives, the ledger is clean",
         check_storms)(drive_storms)


# ── 4. limits (host) ───────────────────────────────────────────────────


def check_limits(obs: dict) -> list:
    return [
        check("the over-allocating job fails", obs["hog_exit"] not in (0, None), f"exit {obs['hog_exit']}"),
        check("it was OOM-killed inside its own unit", obs["oom_in_unit"], obs.get("oom_detail", "")),
        check("its sibling survives", obs["sibling_ok"], f"sibling exit {obs['sibling_exit']}"),
        check("a batch CPU hog does not starve the S6 probe beyond its SLO", obs["probe_ok"],
              obs.get("probe_detail", "")),
    ] + ledger_checks(obs["ledger"])


TICK_P99_SLO_MS = 4.0  # scripts/responsiveness/slo.toml [present] p1_tick_p99_ms


def probe_tick_p99_ms(sb: Sandbox, secs: int) -> float | None:
    """The S6 probe's tick-lateness p99 over ``secs`` seconds, from its merged
    log-bucket histograms (bucket b holds [2^((b-1)/8), 2^(b/8)) us)."""
    probe = Path(__file__).resolve().parent.parent / "responsiveness" / "probe.py"
    io_dir = sb.root / "probe-io"
    out = subprocess.run([sys.executable, str(probe), "--duration", str(secs), "--out", "-", "--mem-mib", "64",
                          "--io-dir", str(io_dir)], capture_output=True, text=True, timeout=secs + 120)
    hist: dict[int, int] = {}
    for line in out.stdout.splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        for b, n in (rec.get("tick", {}).get("hist") or {}).items():
            hist[int(b)] = hist.get(int(b), 0) + int(n)
    total = sum(hist.values())
    if not total:
        return None
    acc = 0
    for b in sorted(hist):
        acc += hist[b]
        if acc >= 0.99 * total:
            return round(2 ** (b / 8) / 1000, 3)
    return None


def unit_result(sb: Sandbox, name: str) -> str:
    """What the job's node logs say about how its command ended."""
    job = job_of(sb, name)
    if not job:
        return ""
    parts = []
    for p in sorted((sb.jobs_dir / job / "logs").glob("*/attempt-*/*")):
        if p.name in ("exit_code", "stderr.log"):
            parts.append(f"{p.name}: {p.read_text(errors='replace')[-300:].strip()}")
    return " | ".join(parts)


def drive_limits(sb: Sandbox) -> dict:
    sb.write_broker(BASE_BROKER + """
[queue.class.batch]
mem_max = "256M"
swap_max = "1K"
cpu_weight = "idle"
""")
    obs: dict = {}
    alloc = ("import time\nb=[]\nfor i in range(64):\n    b.append(bytearray(32<<20))\n    time.sleep(0.02)\n"
             "print('allocated', len(b)*32, 'MiB')")
    sib = sb.launch("sibling", "--class", "batch", "--wait", "60s", "--needs", "cpu=1", script="sleep 6; echo ok")
    hog = sb.launch("oom", "--class", "batch", "--wait", "60s", "--needs", "cpu=1",
                    script=f"exec python3 -c \"{alloc}\"")
    obs["hog_exit"] = sb.wait_exit(hog, 120)
    obs["sibling_exit"] = sb.wait_exit(sib, 120)
    obs["sibling_ok"] = obs["sibling_exit"] == 0
    result = unit_result(sb, "oom")
    log = sb.log("oom")
    # systemd-run --wait reports the unit's result on stderr: the kernel's
    # OOM killer ended this node's own unit, and the allocation never finished.
    obs["oom_in_unit"] = ("result: oom-kill" in result and "blut-cmd-blender-oom-" in result
                          and "allocated" not in result + log)
    obs["oom_detail"] = (result or log)[-400:]
    # CPU hogs in batch, at the idle weight, against the S6 probe.
    base = probe_tick_p99_ms(sb, 5)
    hogs = [sb.launch(f"cpu{i}", "--class", "batch", "--wait", "60s", "--needs", "cpu=1",
                      script="timeout 25 sh -c 'while :; do :; done'") for i in range(4)]
    sb.wait_for(lambda: len(sb.entries("leases")) >= 4, 30)
    loaded = probe_tick_p99_ms(sb, 10)
    for h in hogs:
        kill_group(h, signal.SIGTERM)
    bound = None if base is None else max(TICK_P99_SLO_MS, 1.5 * base + 1.0)
    obs["probe_ok"] = loaded is not None and bound is not None and loaded <= bound
    obs["probe_detail"] = (f"tick p99 {loaded} ms with 4 batch hogs, {base} ms without; bound {bound} ms "
                           f"(the SLO {TICK_P99_SLO_MS} ms, or 1.5 x baseline + 1 ms on a busy host)")
    obs["ledger"] = ledger_obs(sb)
    obs["metrics"] = {"tick_p99_ms_baseline": base, "tick_p99_ms_with_hogs": loaded}
    return obs


scenario("limits", "host",
         "a job past its class MemoryMax is OOM-killed inside its own unit and nothing else dies; "
         "a batch CPU hog does not starve the S6 probe beyond its SLO",
         check_limits, needs=("systemd-run", "systemctl"))(drive_limits)


# ── 5. disk full (host: a tmpfs in a user namespace) ───────────────────


def check_disk_full(obs: dict) -> list:
    return [
        check("a launch on a full admission dir fails", obs["full_exit"] not in (0, None), f"exit {obs['full_exit']}"),
        check("the error is clear (names ENOSPC or the path)", obs["full_clear"], obs["full_msg"][-300:]),
        check("no partial ledger record is left", not obs["partial"], f"{obs['partial'][:3]}"),
        check("a launch on a full job dir fails clearly", obs["jobs_full_clear"], obs["jobs_full_msg"][-300:]),
        check("the queue recovers once space returns", obs["recovered_exit"] == 0, f"exit {obs['recovered_exit']}"),
        check("a failed entry write leaves no temp file behind", not obs["tmp_left"], f"{obs['tmp_left'][:3]}"),
        check("ledger.lock is free at the end", obs["lock_free"]),
    ]


INNER_DISK_FULL = r"""
set -eu
mount -t tmpfs -o size=4m tmpfs "$ROOT/admission"
mount -t tmpfs -o size=4m tmpfs "$ROOT/jobs"
exec "$PY" "$HERE/scenarios.py" --inner-disk-full "$ROOT" "$BLUT"
"""


def drive_disk_full(sb: Sandbox) -> dict:
    probe = subprocess.run(["unshare", "-rm", "true"], capture_output=True)
    if probe.returncode != 0:
        return {"skip": "unprivileged user namespaces are not available"}
    env = dict(sb.env, ROOT=str(sb.root), PY=sys.executable, HERE=str(Path(__file__).resolve().parent),
               BLUT=sb.blut)
    r = subprocess.run(["unshare", "-rm", "sh", "-c", INNER_DISK_FULL], env=env, capture_output=True,
                       text=True, timeout=300)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        raise RuntimeError(f"inner run failed ({r.returncode}): {r.stderr[-500:]}")


def fill_up(path: Path) -> None:
    """Write ``path`` until its filesystem is full, down to the last byte."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    except OSError:
        return  # already full
    try:
        for size in (1 << 16, 1 << 10, 1):
            try:
                while True:
                    os.write(fd, b"\0" * size)
            except OSError:
                pass
    finally:
        os.close(fd)


def inner_disk_full(root: Path, blut: str) -> dict:
    """Runs inside the namespace: admission/ and jobs/ are 1 MiB tmpfs."""
    sb = Sandbox.__new__(Sandbox)
    sb.blut, sb.root, sb.tier, sb.children, sb.units = blut, root, "ci", [], []
    sb.env = dict(os.environ)
    obs: dict = {}
    ok = sb.blut_run("run", "--class", "batch", "--needs", "cpu=1", "--wait", "10s", "--", "true")
    obs["warmup_exit"] = ok.returncode
    if ok.returncode != 0:
        raise RuntimeError(f"warm-up run failed: {(ok.stdout + ok.stderr)[-400:]}")
    # Fill the admission dir.
    fill = root / "admission" / "filler"
    fill_up(fill)
    events_before = (root / "admission" / "events.jsonl").read_bytes() if (root / "admission" / "events.jsonl").exists() else b""
    r = sb.blut_run("run", "--class", "batch", "--needs", "cpu=1", "--wait", "10s", "--", "true", timeout=60)
    obs["full_exit"] = r.returncode
    obs["full_msg"] = r.stdout + r.stderr
    obs["full_clear"] = bool(re.search(r"No space left|ENOSPC|space", obs["full_msg"])) and "admission" in obs["full_msg"]
    partial = []
    for sub in ("tickets", "leases"):
        d = root / "admission" / sub
        for p in d.iterdir() if d.is_dir() else []:
            if p.suffix == ".json" and not p.name.startswith("."):
                try:
                    json.loads(p.read_text())
                    partial.append(f"left {sub}/{p.name}")
                except ValueError:
                    partial.append(f"partial {sub}/{p.name}")
    ev = (root / "admission" / "events.jsonl").read_bytes() if (root / "admission" / "events.jsonl").exists() else b""
    tail = ev[len(events_before):]
    if ev and not ev.endswith(b"\n"):
        partial.append("events.jsonl ends mid-line")
    for line in tail.splitlines():
        try:
            json.loads(line)
        except ValueError:
            partial.append(f"partial event {line[:80]!r}")
    obs["partial"] = partial
    fill.unlink(missing_ok=True)
    # Fill the jobs dir.
    jfill = root / "jobs" / "filler"
    fill_up(jfill)
    r = sb.blut_run("run", "--class", "batch", "--needs", "cpu=1", "--wait", "10s", "--", "true", timeout=60)
    obs["jobs_full_msg"] = r.stdout + r.stderr
    obs["jobs_full_clear"] = r.returncode != 0 and bool(re.search(r"No space left|ENOSPC", obs["jobs_full_msg"]))
    jfill.unlink(missing_ok=True)
    for d in (root / "jobs").iterdir():
        if d.is_dir():
            shutil.rmtree(d, ignore_errors=True)
    r = sb.blut_run("run", "--class", "batch", "--needs", "cpu=1", "--wait", "10s", "--", "true", timeout=60)
    obs["recovered_exit"] = r.returncode
    sb.blut_run("queue", "gc")
    obs["tmp_left"] = sorted(f"{sub}/{p.name}" for sub in ("tickets", "leases")
                             for p in ((root / "admission" / sub).iterdir() if (root / "admission" / sub).is_dir() else [])
                             if p.name.endswith(".tmp"))
    obs["lock_free"] = lock_free(root / "admission" / "ledger.lock", 5)
    return obs


scenario("disk-full", "host",
         "with the admission dir or the job dir on a full tmpfs, a launch fails closed with a clear "
         "error and no partial record, and the queue works again once space returns",
         check_disk_full, needs=("unshare",))(drive_disk_full)


# ── 6. corrupted inputs ────────────────────────────────────────────────


def check_corrupt(obs: dict) -> list:
    return [
        check("a garbage or truncated events.jsonl line does not stop admission", obs["events_garbage_exit"] == 0,
              f"exit {obs['events_garbage_exit']}"),
        check("new events are appended on a line of their own", obs["events_appended_clean"]),
        check("an unknown event kind does not stop the readers", obs["unknown_kind_status_ok"]),
        check("a garbage ticket or lease file does not stop admission", obs["entry_garbage_exit"] == 0,
              f"exit {obs['entry_garbage_exit']}"),
        check("a broker.toml with an unknown key is refused, naming the file",
              obs["unknown_key_exit"] not in (0, None) and obs["unknown_key_names_file"],
              obs["unknown_key_msg"][-300:]),
        check("a missing reading with on_missing = admit admits", obs["missing_admit"]),
        check("an error reading with on_error = hold holds, naming the rule", obs["error_holds"],
              obs["error_msg"][-200:]),
        check("an error reading with on_error = admit admits", obs["error_admit"]),
        check("a job dir without a state file is not shown live (#193)", not obs["stateless_live"],
              f"live: {obs['stateless_live']}"),
    ]


def drive_corrupt(sb: Sandbox) -> dict:
    obs: dict = {}
    run1 = ("run", "--class", "batch", "--needs", "cpu=1", "--wait", "10s", "--", "true")
    first = sb.blut_run(*run1)
    if first.returncode != 0:
        raise RuntimeError(f"baseline run failed: {first.stderr[-400:]}")
    ev = sb.admission / "events.jsonl"
    with open(ev, "ab") as f:
        f.write(b'{"event":"admit","job_id":"trunc')  # a truncated line, no newline
    r = sb.blut_run(*run1)
    obs["events_garbage_exit"] = r.returncode
    lines = ev.read_bytes().split(b"\n")
    tail_ok = True
    for line in lines:
        if line.startswith(b'{"event":"admit","job_id":"trunc'):
            tail_ok = tail_ok and line == b'{"event":"admit","job_id":"trunc'
    obs["events_appended_clean"] = tail_ok
    with open(ev, "a") as f:
        f.write("\x00\x01garbage\n")
        f.write(json.dumps({"event": "blender_unknown_kind", "at_ms": 1, "job_id": "x"}) + "\n")
    st = sb.blut_run("queue", "status", "--json")
    hist = sb.blut_run("queue", "history")
    obs["unknown_kind_status_ok"] = st.returncode == 0 and hist.returncode == 0
    for sub, body in (("tickets", "{not json"), ("leases", '{"schema":"blut.ledger.lease/v1","job_id":')):
        (sb.admission / sub).mkdir(exist_ok=True)
        (sb.admission / sub / f"1-blender-corrupt-0.json").write_text(body)
    r = sb.blut_run(*run1)
    obs["entry_garbage_exit"] = r.returncode
    for sub in ("tickets", "leases"):
        (sb.admission / sub / "1-blender-corrupt-0.json").unlink(missing_ok=True)
    # broker.toml with an unknown key
    sb.write_broker(BASE_BROKER + "\n[queue.blender]\nnot_a_key = 1\n")
    r = sb.blut_run(*run1)
    obs["unknown_key_exit"] = r.returncode
    obs["unknown_key_msg"] = r.stdout + r.stderr
    obs["unknown_key_names_file"] = str(sb.root / "broker.toml") in obs["unknown_key_msg"]
    # readings with missing and error values
    sb.write_broker(BASE_BROKER + """
[[rules]]
name = "blender_missing_admits"
metric = "gpu_used_mib"
cmp = "<="
limit = 100
on_missing = "admit"

[[rules]]
name = "blender_error_holds"
metric = "load1"
cmp = "<="
limit = 100
classes = ["batch"]

[[rules]]
name = "blender_error_admits"
metric = "ram_available_gib"
cmp = ">="
limit = 1
on_error = "admit"
""")
    sb.set_readings({"gpu_used_mib": {"missing": "no nvidia-smi (fixture)"},
                     "load1": {"error": "loadavg unreadable (fixture)"},
                     "ram_available_gib": {"error": "meminfo unreadable (fixture)"},
                     "cpu_count": 4})
    env = {"BLUT_RULES_POLL_MS": "100"}
    held = sb.blut_run("run", "--class", "batch", "--needs", "cpu=1", "--wait", "2s", "--", "true", env=env)
    obs["error_msg"] = held.stdout + held.stderr
    obs["error_holds"] = held.returncode == 75 and "blender_error_holds" in obs["error_msg"]
    ci = sb.blut_run("run", "--class", "ci", "--needs", "cpu=1", "--wait", "5s", "--", "true", env=env)
    # ci is outside the holding rule: missing gpu admits, error ram admits
    obs["missing_admit"] = ci.returncode == 0
    obs["error_admit"] = ci.returncode == 0
    sb.set_readings(None)
    sb.write_broker(BASE_BROKER)
    # #193: a job dir without a state file
    for jid, files in (("20260618-070000-000000001", []), ("20260618-070000-000000002", [".state.lock"])):
        d = sb.jobs_dir / jid
        d.mkdir(parents=True)
        for f in files:
            (d / f).write_text("")
        june = time.mktime((2026, 6, 18, 7, 0, 0, 0, 0, -1))  # as found on the host: months old
        os.utime(d, (june, june))
    obs["stateless_live"] = [j for j in live_jobs(sb.queue_status()) if j.startswith("20260618-")]
    return obs


scenario("corrupt", "ci",
         "corrupted inputs: garbage or truncated ledger lines and entry files, unknown event kinds, a "
         "broker.toml with an unknown key (refused, naming the file), readings with missing and error "
         "values (on_missing/on_error honoured), job dirs without a state file (#193)",
         check_corrupt)(drive_corrupt)


# ── 7. GPU holder and pressure rules from readings fixtures ────────────


def check_readings(obs: dict) -> list:
    return [
        check("a GPU holder reading holds ci, naming the rule", obs["gpu_held"], obs["gpu_msg"][-200:]),
        check("the hold lifts within one poll of the reading clearing",
              obs["gpu_lift_s"] is not None and obs["gpu_lift_s"] <= obs["poll_bound_s"],
              f"{obs['gpu_lift_s']} s (bound {obs['poll_bound_s']} s)"),
        check("a pressure rule for batch holds batch", obs["pressure_batch_held"]),
        check("and leaves interactive alone", obs["pressure_interactive_ok"]),
        check("a per-core limit with no cpu_count follows on_missing", obs["per_core_missing_holds"],
              obs["per_core_msg"][-200:]),
        check("queue rules --eval agrees with admission", obs["eval_agrees"]),
    ]


def drive_readings(sb: Sandbox) -> dict:
    obs: dict = {"poll_bound_s": 2.0}
    sb.write_broker(BASE_BROKER + """
[[rules]]
name = "blender_gpu_trainer"
metric = "gpu_largest_proc_mib"
cmp = "<="
limit = 6144
reason = "a training process holds the GPU"
classes = ["ci"]

[[rules]]
name = "blender_pressure"
metric = "load1_per_core"
cmp = "<="
limit = 2
classes = ["batch"]
""")
    env = {"BLUT_RULES_POLL_MS": "200"}
    sb.set_readings({"gpu_largest_proc_mib": 9800, "load1": 4, "cpu_count": 4})
    r = sb.blut_run("run", "--class", "ci", "--needs", "cpu=1", "--wait", "1s", "--", "true", env=env)
    obs["gpu_msg"] = r.stdout + r.stderr
    obs["gpu_held"] = r.returncode == 75 and "blender_gpu_trainer" in obs["gpu_msg"]
    ev = sb.blut_run("queue", "rules", "--eval", "--class", "ci", env=env)
    obs["eval_agrees"] = ev.returncode == 1
    w = sb.launch("gpu-wait", "--class", "ci", "--needs", "cpu=1", "--wait", "60s", env=env, script=f"touch '{sb.work}/gpu-wait.started'")
    time.sleep(1.0)
    t0 = time.monotonic()
    sb.set_readings({"gpu_largest_proc_mib": 0, "load1": 4, "cpu_count": 4})
    lifted = sb.wait_for(lambda: sb.started("gpu-wait"), 20, every=0.02)
    obs["gpu_lift_s"] = round(time.monotonic() - t0, 3) if lifted else None
    sb.wait_exit(w, 20)
    ev2 = sb.blut_run("queue", "rules", "--eval", "--class", "ci", env=env)
    obs["eval_agrees"] = obs["eval_agrees"] and ev2.returncode == 0
    sb.set_readings({"gpu_largest_proc_mib": 0, "load1": 40, "cpu_count": 4})
    b = sb.blut_run("run", "--class", "batch", "--needs", "cpu=1", "--wait", "1s", "--", "true", env=env)
    obs["pressure_batch_held"] = b.returncode == 75 and "blender_pressure" in (b.stdout + b.stderr)
    i = sb.blut_run("run", "--class", "interactive", "--needs", "cpu=1", "--wait", "5s", "--", "true", env=env)
    obs["pressure_interactive_ok"] = i.returncode == 0
    sb.set_readings({"gpu_largest_proc_mib": 0, "load1": 1})
    # cpu_count absent: load1_per_core cannot be derived; on_missing defaults to hold
    sb.set_readings({"gpu_largest_proc_mib": 0, "load1": 1, "cpu_count": {"missing": "fixture"}})
    m = sb.blut_run("run", "--class", "batch", "--needs", "cpu=1", "--wait", "1s", "--", "true", env=env)
    obs["per_core_msg"] = m.stdout + m.stderr
    obs["per_core_missing_holds"] = m.returncode == 75
    obs["metrics"] = {"gpu_lift_s": obs["gpu_lift_s"]}
    return obs


scenario("readings", "ci",
         "GPU-holder and pressure rules driven by $BLUT_ADMISSION_READINGS fixtures (never a GPU): holds "
         "name their rule, lift within one poll, apply only to their classes, and missing readings "
         "follow on_missing",
         check_readings)(drive_readings)


# ── 8. pause and thaw under load (host); a simulated reboot (ci) ────────


def check_pause(obs: dict) -> list:
    return [
        check("blut pause succeeds", obs["pause_exit"] == 0, obs["pause_msg"][-300:]),
        check("the paused job stops making progress", obs["frozen_still"]),
        check("other running jobs keep running", obs["others_progress"]),
        check("blut unpause resumes it", obs["resumed"]),
        check("everything finishes", obs["all_done"]),
    ] + ledger_checks(obs["ledger"])


def ticker(sb: Sandbox, name: str, secs: int = 60) -> str:
    return (f"i=0; while [ $i -lt {secs * 10} ] && [ ! -e '{sb.work}/all.release' ]; do "
            f"echo $i > '{sb.work}/{name}.tick'; sleep 0.1; i=$((i+1)); done; touch '{sb.work}/{name}.done'")


def tick(sb: Sandbox, name: str) -> int:
    try:
        return int((sb.work / f"{name}.tick").read_text().strip() or 0)
    except (OSError, ValueError):
        return -1


def drive_pause(sb: Sandbox) -> dict:
    sb.write_broker(BASE_BROKER.replace("[queue]\n", '[queue]\nfreezer_selftest_slice = "blut-blender.slice"\n'))
    obs: dict = {}
    p = sb.launch("paused", "--class", "batch", "--needs", "cpu=1", "--wait", "60s", script=ticker(sb, "paused"))
    o = sb.launch("other", "--class", "batch", "--needs", "cpu=1", "--wait", "60s", script=ticker(sb, "other"))
    sb.wait_for(lambda: tick(sb, "paused") > 5 and tick(sb, "other") > 5, 60)
    job = job_of(sb, "paused")
    r = sb.blut_run("pause", job, "--reason", "blender", timeout=120)
    obs["pause_exit"], obs["pause_msg"] = r.returncode, r.stdout + r.stderr
    t1, o1 = tick(sb, "paused"), tick(sb, "other")
    time.sleep(3)
    t2, o2 = tick(sb, "paused"), tick(sb, "other")
    obs["frozen_still"] = r.returncode == 0 and t2 == t1
    obs["others_progress"] = o2 > o1
    u = sb.blut_run("unpause", job, timeout=120)
    obs["resumed"] = u.returncode == 0 and sb.wait_for(lambda: tick(sb, "paused") > t2, 10)
    sb.release("all")
    obs["all_done"] = sb.wait_exit(p, 60) == 0 and sb.wait_exit(o, 60) == 0
    obs["ledger"] = ledger_obs(sb)
    return obs


scenario("pause", "host",
         "blut pause freezes a running job under load and only that job; unpause thaws it; the "
         "ledger is clean after",
         check_pause, needs=("systemd-run", "systemctl"))(drive_pause)


def check_reboot(obs: dict) -> list:
    return [
        check("an earlier boot's lease does not block admission", obs["new_boot_admitted"]),
        check("recover --dry-run decides every interrupted job", not obs["undecided"],
              f"undecided: {obs['undecided']}"),
        check("the running job is relaunched and the waiting one requeued",
              obs["decisions"] == {"held": "relaunch", "waiting": "requeue"}, f"{obs['decisions']}"),
        check("no interrupted job is shown running after recovery", not obs["live_after"],
              f"{obs['live_after']}"),
        check("events.jsonl parses line by line", not obs["ledger"]["bad_event_lines"]),
    ]


def drive_reboot(sb: Sandbox) -> dict:
    obs: dict = {}
    a = sb.launch("held", "--class", "batch", "--needs", "cpu=4", "--wait", "60s")
    sb.wait_for(lambda: sb.started("held"), 30)
    w = sb.launch("waiting", "--class", "batch", "--needs", "cpu=4", "--wait", "60s")
    sb.wait_for(lambda: len(sb.entries("tickets")) >= 1, 30)
    jobs = [job_of(sb, "held"), job_of(sb, "waiting")]
    # The reboot: every process dies at once, mid-lease.
    kill_group(a)
    kill_group(w)
    sb.env["BLUT_BOOT_ID"] = BOOT + "-2"
    r = sb.blut_run("run", "--class", "batch", "--needs", "cpu=4", "--wait", "5s", "--", "true")
    obs["new_boot_admitted"] = r.returncode == 0
    rec = sb.blut_run("queue", "recover", "--dry-run", "--json")
    decided: dict = {}
    try:
        for it in json.loads(rec.stdout).get("jobs", []):
            decided[it.get("job_id")] = it.get("decision")
    except (ValueError, AttributeError):
        pass
    obs["undecided"] = [j for j in jobs if j and j not in decided]
    # the running node may run again (a command is at-least-once); the
    # waiting one never started
    obs["decisions"] = {"held": decided.get(jobs[0]), "waiting": decided.get(jobs[1])}
    obs["recover_out"] = rec.stdout[-500:]
    obs["live_after"] = [j for j in live_jobs(sb.queue_status()) if j in jobs]
    obs["ledger"] = ledger_obs(sb)
    obs["metrics"] = {"recover": rec.stdout[-400:]}
    return obs


scenario("reboot", "ci",
         "a simulated reboot (every process killed, the ledger left mid-lease, a new boot id): the old "
         "lease never blocks, recovery decides every interrupted job",
         check_reboot)(drive_reboot)


# ── 9. clock jumps and PID reuse ──────────────────────────────────────


def check_clock(obs: dict) -> list:
    return [
        check("queue status survives start times in the future and the past", obs["status_ok"],
              obs["status_err"][-200:]),
        check("no negative or absurd elapsed time is shown", not obs["bad_elapsed"], f"{obs['bad_elapsed']}"),
        check("a lease whose lock is free is dead even if its pid is alive (PID reuse)", obs["reused_reaped"]),
        check("a job whose driver pid was reused is not shown running", not obs["reused_job_live"]),
        check("admission still works", obs["admitted"]),
    ] + ledger_checks(obs["ledger"])


def drive_clock(sb: Sandbox) -> dict:
    obs: dict = {}
    # A real lease to copy the shape of.
    sb.launch("model", "--class", "batch", "--needs", "cpu=1", "--wait", "30s")
    sb.wait_for(lambda: sb.started("model"), 30)
    lease_files = [p for p in (sb.admission / "leases").iterdir() if p.suffix == ".json"]
    model = json.loads(lease_files[0].read_text())
    sb.release("all")
    sb.wait_for(lambda: not sb.entries("leases"), 30)
    now = int(time.time() * 1000)
    me = os.getpid()  # alive, but holds no lock: a reused pid
    for tag, ms in (("future", now + 10 * 365 * 86400_000), ("past", 1000)):
        e = dict(model, job_id=f"blender-{tag}", enqueued_ms=ms, admitted_ms=ms, pid=me,
                 lease_id=f"{ms}-{me}-0", needs=dict(model["needs"], cpu_millis=4000))
        (sb.admission / "leases" / f"{ms}-{me}-0.json").write_text(json.dumps(e))
    # Job dirs whose ids say 2099 and 1971, running, with a reused driver pid.
    for jid in ("20990101-000000-000000001", "19710101-000000-000000001"):
        d = sb.jobs_dir / jid
        d.mkdir(parents=True)
        (d / "state").write_text("running")
        (d / "driver").write_text(f"{me} 1 boot={BOOT}\n")
    r = sb.blut_run("queue", "status", "--json")
    obs["status_ok"] = r.returncode == 0
    obs["status_err"] = r.stderr
    bad = []
    try:
        for j in json.loads(r.stdout).get("jobs", []):
            for n in j.get("nodes", []) + [j]:
                el = n.get("elapsed_ms")
                if isinstance(el, int) and (el < 0 or el > 50 * 365 * 86400_000):
                    bad.append(f"{j['job_id']}: {el}")
    except ValueError:
        pass
    obs["bad_elapsed"] = bad
    obs["reused_job_live"] = [j for j in live_jobs(sb.queue_status()) if j.startswith(("2099", "1971"))]
    r = sb.blut_run("run", "--class", "batch", "--needs", "cpu=4", "--wait", "10s", "--", "true")
    obs["admitted"] = r.returncode == 0
    obs["reused_reaped"] = not [e for e in sb.entries("leases") if str(e.get("job_id", "")).startswith("blender-")]
    obs["ledger"] = ledger_obs(sb)
    return obs


scenario("clock", "ci",
         "clock jumps and PID reuse: entries and jobs dated in the future or the past, and a recorded "
         "holder whose pid now belongs to another process, neither block admission nor show live",
         check_clock)(drive_clock)


if __name__ == "__main__" and len(sys.argv) == 4 and sys.argv[1] == "--inner-disk-full":
    print(json.dumps(inner_disk_full(Path(sys.argv[2]), sys.argv[3])))
