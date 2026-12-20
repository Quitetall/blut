#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Judge two-node runs: the same trace on one node against spread over two.

Usage: cluster.py --criteria criteria.toml --schedule SCHEDULE
                  --one DIR [DIR ...] --two DIR [DIR ...]
                  [--out verdict.json] [--smoke]

A two-node schedule (docs/BAKEOFF.md "Two nodes", PT-PROOF2) has a
``[cluster]`` table: its nodes, the first being the submitter, each with the
participation profile it runs under, and a ``placement``. run.sh replays its
trace through arm B (``--one``: every job on the first node, under its
profile) and arm C (``--two``: the jobs spread over every node, each under its
own profile). Each DIR is one repetition. This reads ``[cluster]`` of
criteria.toml and judges:

- correctness: every job ends with the same exit status in every repetition
  of both arms (one difference is WORSE);
- spread: arm C ran work on at least ``nodes_used_min`` nodes (else the
  cluster was not used: at most NO DIFFERENCE), and under ``split`` every job
  ran on the node it was pinned to (else WORSE);
- throughput: makespan (first submit to last exit) and the p50 and p95 job
  completion time (submit to exit), medians over the repetitions; BETTER or
  WORSE only beyond the run-to-run spread and the floor;
- per job: each job's median completion under arm C against arm B's; more
  than ``per_job_slower_max`` jobs slower beyond the tolerance is WORSE.

BETTER overall needs correctness, no WORSE, the cluster used, and a BETTER
on one of ``strict_win``. Fails closed (exit 2) on a missing or truncated
input, a job that did not finish, a run of another schedule or the wrong arm,
an arm-B job that left the first node, a node whose profile in force at the
end of the load was not the schedule's (``nodes.json``), fewer repetitions
than ``min_reps``, or a SMOKE run without ``--smoke``. A ``--smoke`` verdict
reads ``SMOKE (...; not a verdict)`` and exits 0 when the inputs were whole.

Exit codes: 0 BETTER (or a whole SMOKE); 1 WORSE or NO DIFFERENCE; 2
incomplete or bad input.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys

try:
    import tomllib
except ImportError:  # pragma: no cover - Python < 3.11
    tomllib = None

HERE = os.path.dirname(os.path.abspath(__file__))
VERDICT_SCHEMA = "blut.cluster-verdict/v1"
JOB_SCHEMA = "blut.bakeoff-job/v1"
BETTER, WORSE, SAME = "BETTER", "WORSE", "NO DIFFERENCE"
CLUSTER_KEYS = {
    "min_reps",
    "same_exit",
    "nodes_used_min",
    "floor_s",
    "tolerance",
    "per_job_tolerance",
    "per_job_floor_s",
    "per_job_slower_max",
    "strict_win",
}
METRICS = ("makespan_s", "completion_p50_s", "completion_p95_s")


class InputError(Exception):
    """Missing or bad input: exit 2."""


def load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bakeoff = load_module("bakeoff_for_cluster", os.path.join(HERE, "bakeoff.py"))


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def load_criteria(path: str) -> dict:
    if tomllib is None:
        raise InputError("needs Python 3.11+ (tomllib)")
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except (OSError, ValueError) as e:
        raise InputError(f"{path}: {e}") from None
    c = data.get("cluster")
    if not isinstance(c, dict):
        raise InputError(f"{path}: no [cluster] section")
    extra = sorted(set(c) - CLUSTER_KEYS)
    if extra:
        raise InputError(f"{path}: [cluster]: unknown key(s) {extra}")
    missing = sorted(CLUSTER_KEYS - set(c))
    if missing:
        raise InputError(f"{path}: [cluster]: missing key(s) {missing}")
    bad = [m for m in c["strict_win"] if m not in METRICS]
    if bad:
        raise InputError(f"{path}: [cluster] strict_win names unknown metric(s) {bad}")
    return c


def median(values: list) -> float:
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def pct(values: list, q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


def read_json(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except OSError as e:
        raise InputError(f"{path}: unreadable: {e}") from None
    except ValueError:
        raise InputError(f"{path}: not JSON (truncated?)") from None


def load_run(path: str, arm: str, sched: dict, sched_sha: str, smoke: bool) -> dict:
    """One repetition: its jobs (submit, end, exit, where), its nodes and its metrics."""
    meta = read_json(os.path.join(path, "meta.json"))
    b = meta.get("bakeoff") or {}
    if b.get("arm") != arm:
        raise InputError(f"{path}: a run of arm {b.get('arm')!r}, given as arm {arm}")
    if b.get("schedule_sha256") != sched_sha:
        raise InputError(f"{path}: a run of another schedule ({b.get('schedule')!r}, sha256 {b.get('schedule_sha256')})")
    if b.get("smoke") and not smoke:
        raise InputError(f"{path}: a SMOKE run is never a verdict (pass --smoke to check the plumbing)")
    jobs = {}
    jpath = os.path.join(path, "jobs.jsonl")
    try:
        with open(jpath, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError as e:
        raise InputError(f"{jpath}: unreadable: {e}") from None
    for i, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            raise InputError(f"{jpath}:{i}: not JSON (truncated?)") from None
        if rec.get("schema") != JOB_SCHEMA:
            raise InputError(f"{jpath}:{i}: schema {rec.get('schema')!r}, expected {JOB_SCHEMA}")
        job = rec.get("job")
        if rec.get("timed_out") or rec.get("exit") is None or rec.get("submit_unix_ms") is None or rec.get("end_unix_ms") is None:
            raise InputError(f"{jpath}: job {job} did not finish inside the window")
        if rec.get("ran_on") is None:
            raise InputError(f"{jpath}: job {job} has no record of the nodes it ran on")
        jobs[job] = rec
    if not jobs:
        raise InputError(f"{jpath}: no jobs")
    nodes = read_json(os.path.join(path, "nodes.json"))
    if nodes.get("schema") != bakeoff.NODES_SCHEMA or nodes.get("arm") != arm:
        raise InputError(f"{path}/nodes.json: not arm {arm}'s {bakeoff.NODES_SCHEMA}")
    want = sched["cluster"]["nodes"] if arm == "C" else sched["cluster"]["nodes"][:1]
    got = nodes.get("nodes") or []
    if [n.get("name") for n in got] != [n["name"] for n in want]:
        raise InputError(f"{path}/nodes.json: nodes {[n.get('name') for n in got]}, the schedule has {[n['name'] for n in want]}")
    for n, w in zip(got, want):
        shown = n.get("participation") or {}
        if shown.get("profile") != w["profile"]:
            raise InputError(
                f"{path}: node {w['name']} had profile {shown.get('profile')!r} in force, not {w['profile']!r}: "
                "the run did not measure the schedule's profiles"
            )
    first = want[0]["name"]
    if arm == "B":
        for job, rec in jobs.items():
            if rec["ran_on"] != [first]:
                raise InputError(f"{path}: arm B's job {job} ran on {rec['ran_on']}, not on {first} alone")
    completion = {job: (rec["end_unix_ms"] - rec["submit_unix_ms"]) / 1000 for job, rec in jobs.items()}
    values = list(completion.values())
    return {
        "path": path,
        "smoke": bool(b.get("smoke")),
        "jobs": jobs,
        "completion": completion,
        "metrics": {
            "makespan_s": (max(r["end_unix_ms"] for r in jobs.values()) - min(r["submit_unix_ms"] for r in jobs.values())) / 1000,
            "completion_p50_s": pct(values, 0.50),
            "completion_p95_s": pct(values, 0.95),
        },
        "nodes": got,
    }


def compare(one: list, two: list, floor: float, tolerance: float) -> dict:
    """arm C (two) against arm B (one) for a lower-is-better value: medians, spread, verdict."""
    m1, m2 = median(one), median(two)
    spread = max(max(one) - min(one), max(two) - min(two))
    margin = max(spread, floor)
    if m1 - m2 > margin:
        v = BETTER
    elif m2 - m1 > margin + tolerance * m1:
        v = WORSE
    else:
        v = SAME
    return {"one": round(m1, 3), "two": round(m2, 3), "spread": round(spread, 3), "verdict": v}


def judge(crit: dict, sched: dict, ones: list, twos: list) -> dict:
    criteria = {}
    jobs = sorted(ones[0]["jobs"])
    for run in ones + twos:
        if sorted(run["jobs"]) != jobs:
            raise InputError(f"{run['path']}: jobs {sorted(run['jobs'])}, other runs have {jobs}")

    # Correctness.
    diffs = []
    if crit["same_exit"]:
        for job in jobs:
            exits = sorted({r["jobs"][job]["exit"] for r in ones + twos})
            if len(exits) > 1:
                diffs.append(f"{job} exited {exits}")
    criteria["correctness"] = {"verdict": WORSE if diffs else SAME, "differences": diffs}

    # Spread.
    names = [n["name"] for n in sched["cluster"]["nodes"]]
    used, misplaced = set(), []
    for run in twos:
        for job, rec in run["jobs"].items():
            used.update(rec["ran_on"])
            assigned = rec.get("assigned")
            if sched["cluster"]["placement"] == "split" and assigned in names and rec["ran_on"] != [assigned]:
                misplaced.append(f"{job} pinned to {assigned} ran on {rec['ran_on']} ({os.path.basename(run['path'])})")
    spread_v = WORSE if misplaced else SAME
    criteria["spread"] = {
        "verdict": spread_v,
        "placement": sched["cluster"]["placement"],
        "nodes_used": sorted(used),
        "nodes_used_min": crit["nodes_used_min"],
        "cluster_used": len(used) >= crit["nodes_used_min"],
        "misplaced": misplaced,
    }

    # Throughput.
    metrics = {}
    for m in METRICS:
        metrics[m] = compare([r["metrics"][m] for r in ones], [r["metrics"][m] for r in twos], crit["floor_s"], crit["tolerance"])
    tv = [metrics[m]["verdict"] for m in METRICS]
    criteria["throughput"] = {"verdict": WORSE if WORSE in tv else BETTER if BETTER in tv else SAME, "metrics": metrics}

    # Per job.
    per_job, slower = [], []
    for job in jobs:
        a = median([r["completion"][job] for r in ones])
        c = median([r["completion"][job] for r in twos])
        where = sorted({n for r in twos for n in r["jobs"][job]["ran_on"]})
        is_slower = c - a > max(crit["per_job_floor_s"], crit["per_job_tolerance"] * a)
        if is_slower:
            slower.append(job)
        per_job.append({"job": job, "one_s": round(a, 3), "two_s": round(c, 3), "ran_on": where, "slower": is_slower})
    criteria["per_job"] = {
        "verdict": WORSE if len(slower) > crit["per_job_slower_max"] else SAME,
        "slower": slower,
        "slower_max": crit["per_job_slower_max"],
        "jobs": per_job,
    }

    verdicts = [c["verdict"] for c in criteria.values()]
    if WORSE in verdicts:
        overall = WORSE
    elif criteria["spread"]["cluster_used"] and any(metrics[m]["verdict"] == BETTER for m in crit["strict_win"]):
        overall = BETTER
    else:
        overall = SAME
    return {"overall": overall, "criteria": criteria}


def render(v: dict) -> str:
    c = v["criteria"]
    out = [f"# Two nodes: {v['schedule']} ({v['placement']})", "", f"**Verdict: {v['verdict']}**", ""]
    nodes = ", ".join("%s (%s)" % (n["name"], n["profile"]) for n in v["nodes"])
    out.append(f"Nodes: {nodes}. "
               f"Arm B: {v['nodes'][0]['name']} alone, {v['reps']['one']} repetition(s); "
               f"arm C: every node, {v['reps']['two']} repetition(s).")
    out += ["", "| Criterion | Verdict | Detail |", "|---|---|---|"]
    out.append(f"| correctness | {c['correctness']['verdict']} | {'; '.join(c['correctness']['differences']) or 'every job ended alike'} |")
    s = c["spread"]
    detail = f"ran on {', '.join(s['nodes_used'])}" + ("" if s["cluster_used"] else f" (fewer than {s['nodes_used_min']} nodes: the cluster was not used)")
    if s["misplaced"]:
        detail += "; misplaced: " + "; ".join(s["misplaced"])
    out.append(f"| spread | {s['verdict']} | {detail} |")
    for m, r in c["throughput"]["metrics"].items():
        out.append(f"| {m} | {r['verdict']} | one node {r['one']:g} s, two nodes {r['two']:g} s (spread {r['spread']:g} s) |")
    out.append(f"| per_job | {c['per_job']['verdict']} | slower under arm C: {', '.join(c['per_job']['slower']) or 'none'} |")
    out += ["", "| Job | One node (s) | Two nodes (s) | Ran on |", "|---|---|---|---|"]
    for j in c["per_job"]["jobs"]:
        out.append(f"| {j['job']} | {j['one_s']:g} | {j['two_s']:g}{' (slower)' if j['slower'] else ''} | {', '.join(j['ran_on'])} |")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--criteria", default=os.path.join(HERE, "criteria.toml"))
    p.add_argument("--schedule", required=True)
    p.add_argument("--jobs", default=os.path.join(HERE, "jobs.toml"))
    p.add_argument("--one", nargs="+", required=True, help="arm B's runs: the first node alone")
    p.add_argument("--two", nargs="+", required=True, help="arm C's runs: every node")
    p.add_argument("--out")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)
    try:
        crit = load_criteria(args.criteria)
        try:
            sched = bakeoff.load_schedule(args.schedule, bakeoff.load_jobs(args.jobs)["jobs"])
        except bakeoff.BakeoffError as e:
            raise InputError(str(e)) from None
        if sched["cluster"] is None:
            raise InputError(f"{args.schedule}: not a two-node schedule (no [cluster])")
        sched_sha = sha256_file(args.schedule)
        ones = [load_run(d, "B", sched, sched_sha, args.smoke) for d in args.one]
        twos = [load_run(d, "C", sched, sched_sha, args.smoke) for d in args.two]
        smoke = any(r["smoke"] for r in ones + twos)
        if not smoke and min(len(ones), len(twos)) < crit["min_reps"]:
            raise InputError(f"{len(ones)} and {len(twos)} repetition(s); a verdict needs {crit['min_reps']} of each arm")
        result = judge(crit, sched, ones, twos)
    except InputError as e:
        print(f"cluster: {e}", file=sys.stderr)
        return 2
    verdict = f"SMOKE ({result['overall']}; not a verdict)" if smoke else result["overall"]
    v = {
        "schema": VERDICT_SCHEMA,
        "verdict": verdict,
        "overall": result["overall"],
        "smoke": smoke,
        "schedule": sched["name"],
        "schedule_sha256": sched_sha,
        "criteria_sha256": sha256_file(args.criteria),
        "placement": sched["cluster"]["placement"],
        "nodes": sched["cluster"]["nodes"],
        "reps": {"one": len(ones), "two": len(twos)},
        "runs": {"one": [r["path"] for r in ones], "two": [r["path"] for r in twos]},
        "criteria": result["criteria"],
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(v, f, indent=2, sort_keys=True)
            f.write("\n")
    sys.stdout.write(render(v))
    if smoke:
        return 0
    return 0 if result["overall"] == BETTER else 1


if __name__ == "__main__":
    sys.exit(main())
