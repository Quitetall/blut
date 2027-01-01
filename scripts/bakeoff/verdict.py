#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The bake-off verdict: is blut better than today's wrappers? (docs/BAKEOFF.md)

    verdict.py --criteria criteria.toml --wrappers RUN [RUN...] --blut RUN [RUN...]
               [--out verdict.json] [--smoke]

Each RUN is one repetition of one arm, as run.sh leaves it:

- ``summary.json`` (``blut.responsiveness/v1``, S6-harness report.py), whose
  ``run.bakeoff`` names the arm, the repetition and the sha256 of the
  schedule and jobs files;
- ``jobs.jsonl`` (``blut.bakeoff-job/v1``), one record per submission;
- ``metrics.json`` (``blut.bakeoff-metrics/v1``);
- arm B only: ``broker.toml``, the candidate configuration it ran with.

It prints a table and writes ``verdict.json`` (``blut.bakeoff-verdict/v1``)
with BETTER, WORSE or NO DIFFERENCE per metric, per criterion and overall.

Exit codes: 0 BETTER; 1 WORSE or NO DIFFERENCE (H2 is not proven); 2 an
input is missing, truncated, of another schema, from an incomplete or
not-quiet run, from different schedules, a SMOKE run without ``--smoke``,
or the criteria file is bad (fails closed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import sys

try:
    import tomllib
except ImportError:  # pragma: no cover - Python < 3.11
    tomllib = None

CRITERIA_SCHEMA = "blut.bakeoff-criteria/v1"
SUMMARY_SCHEMA = "blut.responsiveness/v1"
JOB_SCHEMA = "blut.bakeoff-job/v1"
METRICS_SCHEMA = "blut.bakeoff-metrics/v1"
VERDICT_SCHEMA = "blut.bakeoff-verdict/v1"
BETTER, WORSE, SAME = "BETTER", "WORSE", "NO DIFFERENCE"
CRITERIA = ("correctness", "throughput", "responsiveness", "resource_safety", "fairness", "supersede", "limits", "overhead")
# [participation] is participation.py's (PT-PROOF) and [cluster] is cluster.py's
# (PT-PROOF2); verdict.py reads neither.
TOP_KEYS = {
    "schema",
    "min_reps",
    "strict_win",
    "correctness",
    "supersede",
    "limits",
    "overhead",
    "metric",
    "participation",
    "cluster",
}
SECTION_KEYS = {
    "correctness": {"same_exit", "same_tests"},
    "supersede": {"required"},
    "limits": {"check_units", "planted_must_die"},
    "overhead": {"blut_cpu_s_p95_max", "first_admit_extra_s_max"},
}
METRIC_KEYS = {"id", "criterion", "source", "direction", "tolerance", "floor", "max"}
METRIC_CRITERIA = ("throughput", "responsiveness", "resource_safety", "fairness")
DERIVED = ("makespan_s", "completion_p50_s", "completion_p95_s", "wait_share_excess", "oom_outside_jobs")


class InputError(Exception):
    """Missing or bad input: exit 2."""


# ---------------------------------------------------------------- criteria


def load_criteria(path: str) -> dict:
    if tomllib is None:
        raise InputError("needs Python 3.11+ (tomllib)")
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except OSError as e:
        raise InputError(f"{path}: unreadable: {e}") from None
    except ValueError as e:
        raise InputError(f"{path}: not TOML: {e}") from None
    extra = sorted(set(data) - TOP_KEYS)
    if extra:
        raise InputError(f"{path}: unknown key(s) {extra}")
    if data.get("schema") != CRITERIA_SCHEMA:
        raise InputError(f"{path}: schema {data.get('schema')!r}, expected {CRITERIA_SCHEMA}")
    for section, keys in SECTION_KEYS.items():
        table = data.get(section)
        if not isinstance(table, dict):
            raise InputError(f"{path}: [{section}] is missing")
        extra = sorted(set(table) - keys)
        if extra:
            raise InputError(f"{path}: [{section}]: unknown key(s) {extra}")
        missing = sorted(keys - set(table))
        if missing:
            raise InputError(f"{path}: [{section}]: missing {missing}")
    if not isinstance(data.get("min_reps"), int) or data["min_reps"] < 1:
        raise InputError(f"{path}: min_reps must be a whole number >= 1")
    for c in data.get("strict_win", []):
        if c not in METRIC_CRITERIA:
            raise InputError(f"{path}: strict_win names {c!r}, not one of {METRIC_CRITERIA}")
    metrics = []
    ids = set()
    for n, m in enumerate(data.get("metric") or [], 1):
        where = f"{path}: [[metric]] #{n}"
        extra = sorted(set(m) - METRIC_KEYS)
        if extra:
            raise InputError(f"{where}: unknown key(s) {extra}")
        missing = sorted((METRIC_KEYS - {"max"}) - set(m))
        if missing:
            raise InputError(f"{where}: missing {missing}")
        if m["id"] in ids:
            raise InputError(f"{where}: id {m['id']!r} appears twice")
        ids.add(m["id"])
        if m["criterion"] not in METRIC_CRITERIA:
            raise InputError(f"{where}: criterion {m['criterion']!r} is not one of {METRIC_CRITERIA}")
        if m["direction"] not in ("lower", "higher"):
            raise InputError(f"{where}: direction must be lower or higher")
        if m["source"] == "derived" and m["id"] not in DERIVED:
            raise InputError(f"{where}: derived metric {m['id']!r} is not one of {DERIVED}")
        if m["source"] == "summary" and len(m["id"].split(".")) != 3:
            raise InputError(f"{where}: a summary metric is PHASE.CHECK.KEY")
        if m["source"] not in ("derived", "summary", "metrics"):
            raise InputError(f"{where}: source must be derived, summary or metrics")
        for k in ("tolerance", "floor") + (("max",) if "max" in m else ()):
            if not isinstance(m[k], (int, float)) or m[k] < 0:
                raise InputError(f"{where}: {k} must be a number >= 0")
        metrics.append(m)
    if not metrics:
        raise InputError(f"{path}: no [[metric]]")
    data["metric"] = metrics
    return data


# ---------------------------------------------------------------- runs


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: str, schema: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except OSError as e:
        raise InputError(f"{path}: missing or unreadable: {e.strerror}") from None
    except ValueError:
        raise InputError(f"{path}: not JSON (truncated?)") from None
    if not isinstance(data, dict) or data.get("schema") != schema:
        raise InputError(f"{path}: schema {data.get('schema') if isinstance(data, dict) else None!r}, expected {schema}")
    return data


def read_jobs(path: str) -> list:
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError as e:
        raise InputError(f"{path}: missing or unreadable: {e.strerror}") from None
    if not text.endswith("\n"):
        raise InputError(f"{path}: the last line is not terminated (truncated?)")
    for i, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            raise InputError(f"{path}:{i}: not JSON (truncated?)") from None
        if rec.get("schema") != JOB_SCHEMA:
            raise InputError(f"{path}:{i}: schema {rec.get('schema')!r}, expected {JOB_SCHEMA}")
        if rec.get("timed_out") or rec.get("never_submitted"):
            raise InputError(f"{path}:{i}: submission {rec.get('sub')} did not finish inside the window (incomplete run)")
        for key in ("sub", "job", "project", "submit_unix_ms", "end_unix_ms", "exit"):
            if rec.get(key) is None:
                raise InputError(f"{path}:{i}: '{key}' is missing")
        out.append(rec)
    if not out:
        raise InputError(f"{path}: no job records")
    return out


def load_run(path: str, arm: str, smoke: bool) -> dict:
    summary = read_json(os.path.join(path, "summary.json"), SUMMARY_SCHEMA)
    bake = ((summary.get("run") or {}).get("bakeoff")) or {}
    if bake.get("arm") != arm:
        raise InputError(f"{path}: summary.json says arm {bake.get('arm')!r}, given as arm {arm}")
    for key in ("rep", "schedule_sha256", "jobs_sha256"):
        if key not in bake:
            raise InputError(f"{path}: summary.json run.bakeoff lacks '{key}'")
    if bake.get("smoke") and not smoke:
        raise InputError(f"{path}: a SMOKE run is never a verdict (pass --smoke to check the plumbing)")
    if summary.get("exit_code") == 3 and not smoke:
        raise InputError(f"{path}: the idle baseline broke an SLO (the host was not quiet)")
    if summary.get("exit_code") == 2:
        raise InputError(f"{path}: the run's report was incomplete")
    run = {
        "path": os.path.abspath(path),
        "arm": arm,
        "rep": bake["rep"],
        "bake": bake,
        "summary": summary,
        "jobs": read_jobs(os.path.join(path, "jobs.jsonl")),
        "metrics": read_json(os.path.join(path, "metrics.json"), METRICS_SCHEMA),
        "inputs": {},
    }
    for name in ("summary.json", "jobs.jsonl", "metrics.json"):
        run["inputs"][name] = sha256_file(os.path.join(path, name))
    if arm == "B":
        broker = os.path.join(path, "broker.toml")
        try:
            with open(broker, "rb") as f:
                run["broker"] = tomllib.load(f)
        except OSError:
            raise InputError(f"{broker}: missing (arm B's limits are checked against it)") from None
        except ValueError as e:
            raise InputError(f"{broker}: not TOML: {e}") from None
        run["inputs"]["broker.toml"] = sha256_file(broker)
    return run


# ---------------------------------------------------------------- metrics


def pct(values: list, q: float):
    s = sorted(values)
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))] if s else None


def compared(rec: dict) -> bool:
    """In the correctness and completion set: not a supersede victim, not planted."""
    return not rec.get("victim_of") and rec.get("expect", "same") == "same"


def derived(run: dict, mid: str):
    jobs = run["jobs"]
    if mid == "makespan_s":
        return (max(r["end_unix_ms"] for r in jobs) - min(r["submit_unix_ms"] for r in jobs)) / 1000
    if mid in ("completion_p50_s", "completion_p95_s"):
        vals = [(r["end_unix_ms"] - r["submit_unix_ms"]) / 1000 for r in jobs if compared(r)]
        if not vals:
            raise InputError(f"{run['path']}: no compared job for {mid}")
        return pct(vals, 0.5 if mid.endswith("p50_s") else 0.95)
    if mid == "wait_share_excess":
        waits = {}
        for r in jobs:
            if r.get("victim_of") or r.get("start_unix_ms") is None:
                continue
            waits.setdefault(r["project"], 0.0)
            waits[r["project"]] += max(0.0, (r["start_unix_ms"] - r["submit_unix_ms"]) / 1000)
        total = sum(waits.values())
        if len(waits) < 2 or total < 1.0:
            return 0.0
        return max(waits.values()) / total - 1 / len(waits)
    if mid == "oom_outside_jobs":
        delta = run["metrics"].get("oom_kill_delta")
        if delta is None:
            raise InputError(f"{run['path']}: metrics.json has no oom_kill_delta")
        # The kernel's count of the planted hogs' own kills, placed per unit
        # by bakeoff.py metrics: one OOM in a unit with OOMPolicy=kill kills
        # every process in it, and /proc/vmstat counts each.
        planted = run["metrics"].get("oom_kill_planted")
        if planted is None:
            raise InputError(
                f"{run['path']}: metrics.json has no oom_kill_planted (written before the kills were placed "
                "by unit; re-run `bakeoff.py metrics --run RUN` on it)"
            )
        if not isinstance(planted, int) or planted < 0 or planted > delta:
            raise InputError(f"{run['path']}: metrics.json oom_kill_planted {planted!r} is not 0..{delta}")
        return delta - planted
    raise InputError(f"unknown derived metric {mid}")


def value(run: dict, m: dict):
    if m["source"] == "derived":
        return derived(run, m["id"])
    if m["source"] == "metrics":
        v = run["metrics"].get(m["id"])
        if v is None:
            raise InputError(f"{run['path']}: metrics.json has no {m['id']}")
        return v
    phase, check, key = m["id"].split(".")
    for ph in run["summary"].get("phases") or []:
        if ph.get("phase") != phase:
            continue
        for c in ph.get("checks") or []:
            if c.get("id") == check:
                v = (c.get("value") or {}).get(key) if isinstance(c.get("value"), dict) else None
                if v is None:
                    raise InputError(f"{run['path']}: summary.json {phase}.{check} has no '{key}'")
                return v
        raise InputError(f"{run['path']}: summary.json phase {phase} has no check {check}")
    raise InputError(f"{run['path']}: summary.json has no phase {phase}")


def judge(m: dict, w: list, b: list) -> dict:
    """One metric: BETTER, WORSE or NO DIFFERENCE, from the medians against the spread."""
    mw, mb = statistics.median(w), statistics.median(b)
    spread = max(max(w) - min(w), max(b) - min(b))
    delta = mb - mw
    gain = -delta if m["direction"] == "lower" else delta
    noise = max(spread, m["floor"])
    entry = {
        "id": m["id"],
        "criterion": m["criterion"],
        "direction": m["direction"],
        "wrappers": w,
        "blut": b,
        "median_wrappers": mw,
        "median_blut": mb,
        "spread": spread,
        "delta": delta,
    }
    worst_b = max(b) if m["direction"] == "lower" else min(b)
    if "max" in m and worst_b > m["max"]:
        entry.update(verdict=WORSE, why=f"arm B reached {worst_b}, above the ceiling {m['max']}")
    elif gain > noise:
        entry.update(verdict=BETTER, why=f"better by {abs(delta):g}, beyond the spread and floor {noise:g}")
    elif -gain > max(noise, m["tolerance"] * abs(mw)):
        entry.update(verdict=WORSE, why=f"worse by {abs(delta):g}, beyond the spread, floor and tolerance")
    else:
        entry.update(verdict=SAME, why=f"|{delta:g}| is inside max(spread, floor) {noise:g} or the tolerance")
    return entry


# ---------------------------------------------------------------- guard criteria


def correctness(crit: dict, wruns: list, bruns: list) -> dict:
    def outcome(rec):
        out = {}
        if crit["correctness"]["same_exit"]:
            out["exit"] = rec["exit"]
        if crit["correctness"]["same_tests"]:
            out["tests"] = rec.get("tests")
        return out

    def table(runs):
        t = {}
        for run in runs:
            for rec in run["jobs"]:
                if compared(rec):
                    t.setdefault(rec["sub"], []).append(outcome(rec))
        return t

    tw, tb = table(wruns), table(bruns)
    if set(tw) != set(tb):
        raise InputError(f"the arms ran different submissions: {sorted(set(tw) ^ set(tb))}")
    losses, flaky = [], []
    for sub in sorted(tw):
        w = tw[sub]
        if any(o != w[0] for o in w):
            flaky.append({"sub": sub, "wrappers": w})
            continue
        bad = [o for o in tb[sub] if o != w[0]]
        if bad:
            losses.append({"sub": sub, "wrappers": w[0], "blut": bad})
    if losses:
        verdict, why = WORSE, f"{len(losses)} job(s) end differently under blut"
    elif flaky:
        verdict, why = SAME, f"{len(flaky)} job(s) are flaky under the wrappers alone; correctness is not established"
    else:
        verdict, why = SAME, f"all {len(tw)} compared job(s) end identically in every repetition"
    return {"verdict": verdict, "why": why, "holds": not losses and not flaky, "losses": losses, "flaky": flaky}


def supersede(crit: dict, bruns: list) -> dict:
    # A victim counts only when it was still queued or running at the moment
    # its superseding push was submitted. One that had already ended had
    # nothing left to cancel, so it says nothing about supersede (the 2026-12-19
    # ci4 run: a warm a1 ended 116 s before a2 existed).
    victims, early = [], 0
    for run in bruns:
        submitted = {r["sub"]: r.get("submit_unix_ms") for r in run["jobs"]}
        for r in run["jobs"]:
            if not r.get("victim_of"):
                continue
            later = submitted.get(r["victim_of"])
            if later is not None and r.get("end_unix_ms") is not None and r["end_unix_ms"] <= later:
                early += 1
                continue
            victims.append((run["rep"], r))
    if not victims or not crit["supersede"]["required"]:
        why = "not exercised by this schedule"
        if early:
            why = f"not exercised: {early} victim(s) ended before their superseding push was submitted"
        return {"verdict": SAME, "why": why, "failed": [], "ended_before_push": early}
    failed = [
        {"rep": rep, "sub": r["sub"], "exit": r["exit"], "start_unix_ms": r.get("start_unix_ms")}
        for rep, r in victims
        if r.get("start_unix_ms") is not None and r["exit"] == 0
    ]
    if failed:
        return {"verdict": WORSE, "why": f"{len(failed)} superseded job(s) ran to success under blut", "failed": failed, "ended_before_push": early}
    return {"verdict": SAME, "why": f"all {len(victims)} superseded job(s) were cancelled or never started", "failed": [], "ended_before_push": early}


def size_bytes(text):
    """systemd's and broker.toml's sizes in bytes; None for infinity or unset."""
    if text is None:
        return None
    t = str(text).strip()
    if t in ("", "infinity", "[not set]"):
        return None
    m = re.fullmatch(r"(\d+)\s*([KMGT]?)", t, re.IGNORECASE)
    if not m:
        return None
    return int(m.group(1)) * {"": 1, "K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}[m.group(2).upper()]


def unit_problems(rec: dict, broker: dict) -> list:
    queue = broker.get("queue") or {}
    cls = rec.get("class")
    want_slice = (queue.get("slices") or {}).get(cls)
    settings = (queue.get("class") or {}).get(cls) or {}
    limits = rec.get("limits") or {}
    if not rec.get("unit") or not limits:
        return ["no unit or limits recorded (stamp.sh read nothing)"]
    probs = []
    if want_slice and limits.get("Slice") != want_slice:
        probs.append(f"Slice {limits.get('Slice')!r}, want {want_slice!r}")
    for key, prop in (("mem_max", "MemoryMax"), ("swap_max", "MemorySwapMax")):
        want = size_bytes(settings.get(key))
        if want is not None:
            got = size_bytes(limits.get(prop))
            if got is None or got > want:
                probs.append(f"{prop} {limits.get(prop)!r}, want at most {settings[key]!r}")
    weight = settings.get("cpu_weight")
    if isinstance(weight, int) and limits.get("CPUWeight") != str(weight):
        probs.append(f"CPUWeight {limits.get('CPUWeight')!r}, want {weight}")
    io = settings.get("io_weight")
    if isinstance(io, int) and limits.get("IOWeight") != str(io):
        probs.append(f"IOWeight {limits.get('IOWeight')!r}, want {io}")
    return probs


def limits(crit: dict, bruns: list) -> dict:
    checked, bad = 0, []
    for run in bruns:
        for r in run["jobs"]:
            if r.get("victim_of") and r.get("start_unix_ms") is None:
                continue  # never started: no unit to read
            if crit["limits"]["check_units"] and r.get("kind") == "jobs":
                checked += 1
                for p in unit_problems(r, run["broker"]):
                    bad.append({"rep": run["rep"], "sub": r["sub"], "problem": p})
            if crit["limits"]["planted_must_die"] and r.get("expect") == "oom_under_blut" and r["exit"] == 0:
                bad.append({"rep": run["rep"], "sub": r["sub"], "problem": "the planted memory hog survived its cap"})
    if bad:
        return {"verdict": WORSE, "why": f"{len(bad)} limit problem(s)", "problems": bad, "checked": checked}
    if not checked:
        return {"verdict": SAME, "why": "not exercised (no unit recorded: a trace schedule)", "problems": [], "checked": 0}
    return {"verdict": SAME, "why": f"{checked} unit(s) carry their class's slice and limits", "problems": [], "checked": checked}


def overhead(crit: dict, wruns: list, bruns: list) -> dict:
    o = crit["overhead"]
    cpu = [r["driver_cpu_s"] for run in bruns for r in run["jobs"] if r.get("driver_cpu_s") is not None and compared(r)]
    first = []
    for runs in (wruns, bruns):
        waits = []
        for run in runs:
            jobs = sorted(run["jobs"], key=lambda r: r["submit_unix_ms"])
            if jobs and jobs[0].get("start_unix_ms") is not None:
                waits.append((jobs[0]["start_unix_ms"] - jobs[0]["submit_unix_ms"]) / 1000)
        first.append(statistics.median(waits) if waits else None)
    out = {"blut_cpu_s_p95": pct(cpu, 0.95), "first_admit_s": {"wrappers": first[0], "blut": first[1]}}
    problems = []
    if out["blut_cpu_s_p95"] is not None and out["blut_cpu_s_p95"] > o["blut_cpu_s_p95_max"]:
        problems.append(f"blut's CPU per job p95 {out['blut_cpu_s_p95']} s > {o['blut_cpu_s_p95_max']} s")
    if None not in first and first[1] - first[0] > o["first_admit_extra_s_max"]:
        problems.append(f"blut took {first[1] - first[0]:.2f} s longer to start the first job (> {o['first_admit_extra_s_max']} s)")
    if problems:
        out.update(verdict=WORSE, why="; ".join(problems))
    elif out["blut_cpu_s_p95"] is None and None in first:
        out.update(verdict=SAME, why="not exercised (no driver CPU or start time recorded)")
    else:
        out.update(verdict=SAME, why="within the overhead limits")
    return out


# ---------------------------------------------------------------- verdict


def evaluate(crit: dict, wruns: list, bruns: list, smoke: bool) -> dict:
    for arm, runs in (("W", wruns), ("B", bruns)):
        if not runs:
            raise InputError(f"no runs for arm {arm}")
        if len(runs) < crit["min_reps"] and not smoke:
            raise InputError(f"arm {arm} has {len(runs)} repetition(s); criteria need {crit['min_reps']}")
        reps = [r["rep"] for r in runs]
        if len(set(reps)) != len(reps):
            raise InputError(f"arm {arm} repeats a repetition number: {reps}")
    keys = {(r["bake"]["schedule_sha256"], r["bake"]["jobs_sha256"]) for r in wruns + bruns}
    if len(keys) != 1:
        raise InputError("the runs replayed different schedule or jobs files")
    results = {"correctness": correctness(crit, wruns, bruns)}
    metric_rows = []
    for m in crit["metric"]:
        w = [value(r, m) for r in wruns]
        b = [value(r, m) for r in bruns]
        metric_rows.append(judge(m, w, b))
    for c in METRIC_CRITERIA:
        rows = [row for row in metric_rows if row["criterion"] == c]
        if any(row["verdict"] == WORSE for row in rows):
            v = WORSE
        elif any(row["verdict"] == BETTER for row in rows):
            v = BETTER
        else:
            v = SAME
        results[c] = {"verdict": v, "metrics": [row["id"] for row in rows]}
    results["supersede"] = supersede(crit, bruns)
    results["limits"] = limits(crit, bruns)
    results["overhead"] = overhead(crit, wruns, bruns)
    worse = [c for c in CRITERIA if results[c]["verdict"] == WORSE]
    wins = [c for c in crit["strict_win"] if results[c]["verdict"] == BETTER]
    if worse:
        overall, why = WORSE, f"WORSE on {', '.join(worse)}"
    elif not results["correctness"]["holds"]:
        overall, why = SAME, "correctness is not established (flaky under the wrappers)"
    elif wins:
        overall, why = BETTER, f"correct, nothing worse, and better on {', '.join(wins)}"
    else:
        overall, why = SAME, f"correct and nothing worse, but no strict win on {', '.join(crit['strict_win'])}"
    return {
        "schema": VERDICT_SCHEMA,
        "smoke": smoke,
        "overall": overall if not smoke else f"SMOKE ({overall}; not a verdict)",
        "why": why,
        "criteria": results,
        "metrics": metric_rows,
        "runs": [{"arm": r["arm"], "rep": r["rep"], "path": r["path"], "sha256": r["inputs"]} for r in wruns + bruns],
        "schedule_sha256": next(iter(keys))[0],
        "jobs_sha256": next(iter(keys))[1],
    }


def table(v: dict) -> str:
    rows = ["| Criterion | Metric | Wrappers | blut | Spread | Verdict |", "|---|---|---|---|---|---|"]
    for row in v["metrics"]:
        rows.append(
            f"| {row['criterion']} | {row['id']} | {row['median_wrappers']:g} | {row['median_blut']:g} "
            f"| {row['spread']:g} | {row['verdict']} |"
        )
    rows.append("")
    for c in CRITERIA:
        r = v["criteria"][c]
        rows.append(f"- {c}: **{r['verdict']}**" + (f" ({r['why']})" if r.get("why") else ""))
    rows.append("")
    rows.append(f"Overall: **{v['overall']}**: {v['why']}.")
    return "\n".join(rows) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--criteria", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "criteria.toml"))
    p.add_argument("--wrappers", nargs="+", default=[], help="arm W run directories")
    p.add_argument("--blut", nargs="+", default=[], help="arm B run directories")
    p.add_argument("--out", help="write verdict.json here")
    p.add_argument("--smoke", action="store_true", help="accept SMOKE runs and one repetition; never a verdict")
    args = p.parse_args(argv)
    try:
        crit = load_criteria(args.criteria)
        wruns = [load_run(d, "W", args.smoke) for d in args.wrappers]
        bruns = [load_run(d, "B", args.smoke) for d in args.blut]
        v = evaluate(crit, wruns, bruns, args.smoke)
        v["criteria_sha256"] = sha256_file(args.criteria)
    except InputError as err:
        print(f"verdict: {err}", file=sys.stderr)
        return 2
    print(table(v), end="")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(v, f, indent=2, sort_keys=True)
            f.write("\n")
    if args.smoke:
        return 0
    return 0 if v["overall"] == BETTER else 1


if __name__ == "__main__":
    sys.exit(main())
