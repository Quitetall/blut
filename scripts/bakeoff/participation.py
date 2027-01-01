#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Judge participation runs: frame times under `present`, CPU use under `away`.

Usage: participation.py --criteria criteria.toml --schedule SCHEDULE
                        --runs DIR [DIR ...] [--out verdict.json] [--smoke]

The participation proof (docs/BAKEOFF.md "Participation", PT-PROOF) runs a
schedule with a ``profile`` through arm B only. Each run directory is one
repetition from run.sh. This reads ``[participation]`` of criteria.toml and
the schedule's profile, and for each run checks:

- the profile was in force: every sample of phase L shows the forced presence
  state, and the CPU caps the kernel enforces on blut's queue slices
  (sample.py ``limits``) are within the profile's (``present``) or absent
  (``away``);
- ``present``: the host kept memory free for the desktop: ``MemAvailable``
  in every phase-L sample is at least ``memory_available_min`` (the profile
  admits by what is free less its ``ram_reserve`` and caps no slice's
  memory, docs/PARTICIPATION.md P15);
- ``present``: the frame-time probe's phase L against its idle phase A of the
  same run: p50, p95 and p99 frame time within the allowed ratios (a rise
  under the floor is no difference), and the missed-frame fraction at most
  ``missed_fraction_delta_max`` above idle;
- ``away``: while the trace's declared CPU demand (its nodes started as soon as
  their dependencies end, from each job's recorded submission) is at or above
  the host's cores, the host's CPU busy fraction (``/proc/stat`` in
  samples.jsonl) is at least ``busy_fraction_min``.

A run PASSes when every check holds; the verdict is PASS when every run
passes and there are at least ``min_reps`` of them. Fails closed (exit 2) on a
missing or bad input, a run of another schedule, a SMOKE run without
``--smoke``, an idle phase that missed frames (the host was not quiet) or a
load that never saturated the host (nothing to judge). A ``--smoke`` verdict
reads ``SMOKE (...; not a verdict)`` and exits 0 when the inputs were whole.

Exit codes: 0 PASS (or a whole SMOKE); 1 FAIL; 2 incomplete or bad input.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import sys

try:
    import tomllib
except ImportError:  # pragma: no cover - Python < 3.11
    tomllib = None

HERE = os.path.dirname(os.path.abspath(__file__))
RESP = os.path.join(os.path.dirname(HERE), "responsiveness")
VERDICT_SCHEMA = "blut.participation-verdict/v1"
SAMPLE_SCHEMA = "blut.resp-sample/v1"
PASS, FAIL = "PASS", "FAIL"
SECTION_KEYS = {
    "": {"min_reps", "present", "away"},
    "present": {
        "idle_missed_fraction_max",
        "p50_ratio_max",
        "p95_ratio_max",
        "p99_ratio_max",
        "ratio_floor_ms",
        "missed_fraction_delta_max",
        "cpu_cap_max_fraction",
        "memory_available_min",
    },
    "away": {"busy_fraction_min", "saturated_s_min", "ramp_s"},
}


class InputError(Exception):
    """Missing or bad input: exit 2."""


def load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


frametime = load_module("frametime", os.path.join(RESP, "frametime.py"))
bakeoff = load_module("bakeoff", os.path.join(HERE, "bakeoff.py"))


def read_toml(path: str) -> dict:
    if tomllib is None:
        raise InputError("needs Python 3.11+ (tomllib)")
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except OSError as e:
        raise InputError(f"{path}: unreadable: {e}") from None
    except ValueError as e:
        raise InputError(f"{path}: not TOML: {e}") from None


def parse_size(text) -> int:
    m = re.fullmatch(r"\s*(\d+)\s*([KMGT]?)\s*", str(text))
    if not m:
        raise InputError(f"not a size (K, M, G or T): {text!r}")
    return int(m.group(1)) * 1024 ** "_KMGT".index(m.group(2) or "_")


def load_criteria(path: str) -> dict:
    """``[participation]`` of criteria.toml: every key required, none unknown."""
    data = read_toml(path)
    table = data.get("participation")
    if not isinstance(table, dict):
        raise InputError(f"{path}: [participation] is missing")
    for section, keys in SECTION_KEYS.items():
        t = table if section == "" else table.get(section)
        where = f"{path}: [participation{'.' + section if section else ''}]"
        if not isinstance(t, dict):
            raise InputError(f"{where} is missing")
        extra = sorted(set(t) - keys)
        if extra:
            raise InputError(f"{where}: unknown key(s) {extra}")
        missing = sorted(keys - set(t))
        if missing:
            raise InputError(f"{where}: missing {missing}")
        for k in keys - {"present", "away", "memory_available_min"}:
            v = t[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
                raise InputError(f"{where}: {k} must be a number >= 0")
    if not isinstance(table["min_reps"], int) or table["min_reps"] < 1:
        raise InputError(f"{path}: [participation] min_reps must be a whole number >= 1")
    crit = {"min_reps": table["min_reps"], "present": dict(table["present"]), "away": dict(table["away"])}
    crit["present"]["memory_available_min_bytes"] = parse_size(table["present"]["memory_available_min"])
    with open(path, "rb") as f:
        crit["sha256"] = hashlib.sha256(f.read()).hexdigest()
    return crit


def read_json(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except OSError as e:
        raise InputError(f"{path}: missing: {e}") from None
    except ValueError:
        raise InputError(f"{path}: not JSON (truncated?)") from None


def read_jsonl(path: str, schema=None) -> list:
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for n, raw in enumerate(f, 1):
                if not raw.strip():
                    continue
                try:
                    rec = json.loads(raw)
                except ValueError:
                    raise InputError(f"{path}:{n}: not JSON (truncated?)") from None
                if schema and rec.get("schema") != schema:
                    raise InputError(f"{path}:{n}: schema {rec.get('schema')!r}, expected {schema}")
                out.append(rec)
    except OSError as e:
        raise InputError(f"{path}: missing: {e}") from None
    return out


# ---------------------------------------------------------------- a run


def load_run(path: str, sched: dict, sched_sha: str, smoke: bool) -> dict:
    meta = read_json(os.path.join(path, "meta.json"))
    bake = meta.get("bakeoff") or {}
    if bake.get("arm") != "B":
        raise InputError(f"{path}: meta.json says arm {bake.get('arm')!r}; participation runs are arm B")
    if bake.get("schedule_sha256") != sched_sha:
        raise InputError(f"{path}: a run of another schedule (sha256 {bake.get('schedule_sha256')})")
    if bake.get("smoke") and not smoke:
        raise InputError(f"{path}: a SMOKE run is never a verdict (pass --smoke to check the plumbing)")
    phases = {}
    for name, start, end in frametime.read_phases(os.path.join(path, "phases.jsonl")):
        phases[name] = (start, end)
    for name in ("A", "L"):
        if name not in phases:
            raise InputError(f"{path}: phases.jsonl has no phase {name}")
    host_cpus = meta.get("host_cpus")
    if not isinstance(host_cpus, int) or host_cpus < 1:
        raise InputError(f"{path}: meta.json has no host_cpus")
    run = {
        "path": os.path.abspath(path),
        "rep": bake.get("rep"),
        "host_cpus": host_cpus,
        "phases": phases,
        "samples": read_jsonl(os.path.join(path, "samples.jsonl"), SAMPLE_SCHEMA),
        "jobs": read_jsonl(os.path.join(path, "jobs.jsonl")),
        "broker": read_toml(os.path.join(path, "broker.toml")),
        "frametime": None,
    }
    ft = os.path.join(path, "frametime.jsonl")
    if sched["frametime"]:
        try:
            run["frametime"] = frametime.summarize(ft, os.path.join(path, "phases.jsonl"))
        except frametime.InputError as e:
            raise InputError(str(e)) from None
    return run


def in_phase(run: dict, name: str, t_ms: int) -> bool:
    start, end = run["phases"][name]
    return start <= t_ms <= end


def queue_slices(broker: dict) -> list:
    slices = ((broker.get("queue") or {}).get("slices")) or {}
    return sorted({v for v in slices.values() if isinstance(v, str)})


def cap_problem(lim: dict, profile: str, host_cpus: int, crit: dict):
    """What is wrong with one sample's caps on one slice, or None."""
    cores = lim.get("cpu_max_cores")
    if profile == "present":
        cap = crit["present"]["cpu_cap_max_fraction"] * host_cpus
        if cores is None or cores > cap + 1e-9:
            return f"CPU cap {cores} cores, want at most {cap:g}"
        return None
    if cores is not None and cores < host_cpus:
        return f"CPU capped at {cores:g} cores under away"
    if lim.get("cpus_allowed") is not None:
        return f"CPUs pinned to {lim['cpus_allowed']} under away"
    return None


def profile_in_force(run: dict, profile: str, crit: dict) -> list:
    """Problems with the forced presence and the kernel's caps in phase L."""
    probs = []
    samples = [s for s in run["samples"] if in_phase(run, "L", s.get("t_unix_ms", -1))]
    if not samples:
        return ["no sample in phase L"]
    wrong = [s for s in samples if (((s.get("presence") or {}).get("override") or {}).get("state")) != profile]
    if wrong:
        probs.append(f"{len(wrong)} of {len(samples)} phase-L samples do not show presence forced to {profile}")
    slices = queue_slices(run["broker"])
    if not slices:
        return probs + ["broker.toml maps no class to a slice: no cap to check"]
    seen = 0
    bad: dict = {}  # slice -> (count, first problem)
    for s in samples:
        for name in slices:
            cg = (s.get("cgroups") or {}).get(name) or {}
            if cg.get("absent") or "limits" not in cg:
                continue
            seen += 1
            prob = cap_problem(cg["limits"], profile, run["host_cpus"], crit)
            if prob:
                n, first = bad.get(name, (0, f"{prob} at {s['t_unix_ms']}"))
                bad[name] = (n + 1, first)
    for name, (n, first) in sorted(bad.items()):
        probs.append(f"{name}: the {profile} cap was not in force in {n} phase-L sample(s); first: {first}")
    if not seen:
        probs.append(f"none of {slices} existed with limits during phase L")
    if profile == "present":
        probs += memory_problems(samples, crit)
    return probs


def memory_problems(samples: list, crit: dict) -> list:
    """``present``: phase-L samples whose host ``MemAvailable`` fell below
    ``memory_available_min``, or that did not read it (fails closed)."""
    floor = crit["present"]["memory_available_min_bytes"]
    low, unread = [], 0
    for s in samples:
        kb = (s.get("meminfo") or {}).get("MemAvailable_kb")
        if not isinstance(kb, int):
            unread += 1
        elif kb * 1024 < floor:
            low.append((s.get("t_unix_ms"), kb * 1024))
    probs = []
    if unread:
        probs.append(f"{unread} of {len(samples)} phase-L samples have no MemAvailable")
    if low:
        t, b = min(low, key=lambda x: x[1])
        probs.append(
            f"free memory below {crit['present']['memory_available_min']} in {len(low)} phase-L "
            f"sample(s); lowest {b} bytes at {t}"
        )
    return probs


def ratio_ok(load, idle, ratio_max, floor_ms) -> bool:
    return load - idle <= floor_ms or load <= idle * ratio_max


def judge_present(run: dict, crit: dict, smoke: bool) -> dict:
    c = crit["present"]
    ft = run["frametime"]
    if ft is None:
        raise InputError(f"{run['path']}: the present schedule has no [frametime]")
    a, l = ft["phases"].get("A"), ft["phases"].get("L")
    for name, ph in (("A", a), ("L", l)):
        if not ph or not ph["frames"]:
            raise InputError(f"{run['path']}: no frames in phase {name}")
    if a["missed_fraction"] > c["idle_missed_fraction_max"] and not smoke:
        raise InputError(
            f"{run['path']}: the idle phase missed {a['missed_fraction']:.4f} of its frames "
            f"(> {c['idle_missed_fraction_max']}): the host was not quiet"
        )
    probs = []
    for q in ("p50", "p95", "p99"):
        if not ratio_ok(l[f"{q}_ms"], a[f"{q}_ms"], c[f"{q}_ratio_max"], c["ratio_floor_ms"]):
            probs.append(f"frame time {q} {l[q + '_ms']} ms under load vs {a[q + '_ms']} ms idle (> x{c[q + '_ratio_max']})")
    delta = l["missed_fraction"] - a["missed_fraction"]
    if delta > c["missed_fraction_delta_max"]:
        probs.append(f"missed frames {l['missed_fraction']:.4f} under load vs {a['missed_fraction']:.4f} idle (+{delta:.4f})")
    return {"idle": a, "load": l, "missed_fraction_delta": delta, "problems": probs}


def demand_intervals(sched: dict, run: dict) -> list:
    """[(start_ms, end_ms, cores)] of every trace node, started as soon as its
    job was submitted and its dependencies ended, at load.py's durations."""
    jobs = {}
    with open(sched["trace"], encoding="utf-8") as f:
        for raw in f:
            if raw.strip():
                rec = json.loads(raw)
                jobs[rec["job"]] = rec
    out = []
    scale = sched["time_scale"]
    for rec in run["jobs"]:
        job = jobs.get(rec.get("job"))
        if job is None or rec.get("submit_unix_ms") is None:
            continue
        ends = {}
        pending = list(job["nodes"])
        while pending:
            progressed = False
            for node in list(pending):
                deps = node.get("after") or []
                if all(d in ends for d in deps):
                    start = max([rec["submit_unix_ms"]] + [ends[d] for d in deps])
                    end = start + max(1, math.ceil(node["duration_s"] * scale)) * 1000
                    ends[node["id"]] = end
                    out.append((start, end, int(node.get("cpu") or 0)))
                    pending.remove(node)
                    progressed = True
            if not progressed:
                raise InputError(f"{sched['trace']}: job {job['job']} has a dependency cycle or unknown dependency")
    return out


def saturated(intervals: list, cpus: int) -> list:
    """Spans [(start, end)] where the summed demand is at least ``cpus``."""
    events = sorted([(s, c) for s, _, c in intervals] + [(e, -c) for _, e, c in intervals])
    spans, level, since = [], 0, None
    for i, (t, dc) in enumerate(events):
        level += dc
        if i + 1 < len(events) and events[i + 1][0] == t:
            continue
        if level >= cpus and since is None:
            since = t
        elif level < cpus and since is not None:
            spans.append((since, t))
            since = None
    return spans


def judge_away(run: dict, sched: dict, crit: dict, smoke: bool) -> dict:
    c = crit["away"]
    if sched["kind"] != "trace":
        raise InputError(f"{sched['path']}: the away check reads declared demand from a trace schedule")
    spans = saturated(demand_intervals(sched, run), run["host_cpus"])
    ramp = c["ramp_s"] * 1000
    spans = [(s + ramp, e) for s, e in spans if e > s + ramp]
    busy = total = 0
    secs = 0.0
    samples = [s for s in run["samples"] if s.get("stat") and in_phase(run, "L", s.get("t_unix_ms", -1))]
    for prev, cur in zip(samples, samples[1:]):
        t0, t1 = prev["t_unix_ms"], cur["t_unix_ms"]
        if not any(s <= t0 and t1 <= e for s, e in spans):
            continue
        busy += cur["stat"]["busy"] - prev["stat"]["busy"]
        total += cur["stat"]["total"] - prev["stat"]["total"]
        secs += (t1 - t0) / 1000
    out = {"saturated_s": round(secs, 1), "busy_fraction": (busy / total) if total else None, "problems": [], "notes": []}
    if secs < c["saturated_s_min"]:
        if smoke:
            out["notes"].append(f"not exercised: {secs:.0f} s saturated (< {c['saturated_s_min']} s)")
            return out
        raise InputError(
            f"{run['path']}: the load saturated the host's {run['host_cpus']} cores for {secs:.0f} s "
            f"(< {c['saturated_s_min']} s): nothing to judge"
        )
    if out["busy_fraction"] < c["busy_fraction_min"]:
        out["problems"].append(
            f"CPU busy {out['busy_fraction']:.3f} while demand exceeded the cores (< {c['busy_fraction_min']})"
        )
    return out


def evaluate(crit: dict, sched: dict, runs: list, smoke: bool) -> dict:
    profile = sched["profile"]
    if not runs:
        raise InputError("no runs")
    if len(runs) < crit["min_reps"] and not smoke:
        raise InputError(f"{len(runs)} repetition(s); criteria need {crit['min_reps']}")
    reps = [r["rep"] for r in runs]
    if len(set(reps)) != len(reps):
        raise InputError(f"a repetition number repeats: {reps}")
    results = []
    for run in runs:
        res = {"rep": run["rep"], "path": run["path"], "profile_problems": profile_in_force(run, profile, crit)}
        if profile == "present":
            res["frametime"] = judge_present(run, crit, smoke)
            probs = res["profile_problems"] + res["frametime"]["problems"]
        else:
            res["utilisation"] = judge_away(run, sched, crit, smoke)
            if run["frametime"]:
                res["frametime_phases"] = run["frametime"]["phases"]
            probs = res["profile_problems"] + res["utilisation"]["problems"]
        res["verdict"] = FAIL if probs else PASS
        res["problems"] = probs
        results.append(res)
    overall = PASS if all(r["verdict"] == PASS for r in results) else FAIL
    return {
        "schema": VERDICT_SCHEMA,
        "profile": profile,
        "schedule": os.path.basename(sched["path"]),
        "criteria_sha256": crit["sha256"],
        "smoke": smoke,
        "overall": overall if not smoke else f"SMOKE ({overall}; not a verdict)",
        "runs": results,
    }


def render(v: dict) -> str:
    lines = [f"# Participation: {v['profile']} ({v['schedule']})", "", f"Overall: **{v['overall']}**", ""]
    for r in v["runs"]:
        lines.append(f"## Repetition {r['rep']}: {r['verdict']}")
        ft = r.get("frametime")
        if ft:
            a, l = ft["idle"], ft["load"]
            lines.append("| | idle (A) | load (L) |")
            lines.append("|---|---|---|")
            for q in ("p50_ms", "p95_ms", "p99_ms", "missed_fraction", "frames"):
                lines.append(f"| {q} | {a[q]} | {l[q]} |")
        u = r.get("utilisation")
        if u:
            lines.append(f"CPU busy {u['busy_fraction']} over {u['saturated_s']} s of saturated demand.")
            lines.extend(f"- note: {n}" for n in u["notes"])
        for p in r["problems"]:
            lines.append(f"- {p}")
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--criteria", default=os.path.join(HERE, "criteria.toml"))
    p.add_argument("--schedule", required=True)
    p.add_argument("--jobs", default=os.path.join(HERE, "jobs.toml"))
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--smoke", action="store_true", help="accept SMOKE runs and one repetition; never a verdict")
    args = p.parse_args(argv)
    try:
        crit = load_criteria(args.criteria)
        try:
            sched = bakeoff.load_schedule(args.schedule, bakeoff.load_jobs(args.jobs)["jobs"])
        except bakeoff.BakeoffError as e:
            raise InputError(str(e)) from None
        if not sched["profile"]:
            raise InputError(f"{args.schedule}: not a participation schedule (no profile)")
        with open(args.schedule, "rb") as f:
            sched_sha = hashlib.sha256(f.read()).hexdigest()
        runs = [load_run(d, sched, sched_sha, args.smoke) for d in args.runs]
        v = evaluate(crit, sched, runs, args.smoke)
    except InputError as e:
        print(f"participation.py: {e}", file=sys.stderr)
        return 2
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(v, f, indent=2, sort_keys=True)
            f.write("\n")
    print(render(v))
    if args.smoke:
        return 0
    return 0 if v["overall"] == PASS else 1


if __name__ == "__main__":
    sys.exit(main())
