#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Write the bake-off verdict fixtures of tools/test_bakeoff.py.

Four synthetic runs (two repetitions of each arm) of the ci4 schedule's
shape, carrying only the fields verdict.py reads:

- ``base``: a clear win for blut. Every compared job ends as under the
  wrappers, the superseded job is cancelled, the memory hog dies in its own
  unit, the makespan and the probe's latencies drop well beyond the
  repetition spread.
- ``inside_spread``: blut is 50 s faster on the median, but the wrappers'
  repetitions differ by 100 s: no difference.

The test plants a correctness loss, missing and truncated files and bad
criteria by changing copies of ``base``.

    python3 tools/fixtures/bakeoff/gen_fixtures.py [OUT_DIR] [VARIANT]

The committed ``runs/`` directory is ``base``; the test checks it equals
this script's output.
"""

import copy
import json
import os
import shutil
import sys

T0 = 1_800_000_000_000
HERE = os.path.dirname(os.path.abspath(__file__))
SCHEDULE_SHA = "a" * 64
JOBS_SHA = "b" * 64
GIB = 1 << 30

# sub, job, project, class, victim_of, expect, tests
SUBS = [
    ("a1", "blut-fast", "blut", "ci", "a2", "same", {"passed": 120, "failed": 0, "ignored": 1}),
    ("b1", "lamquant-gate", "lamquant", "ci", None, "same", {"passed": 14, "failed": 0, "ignored": 0}),
    ("c1", "cookbooks-test", "cookbooks", "ci", None, "same", {"passed": 230, "failed": 0, "ignored": 4}),
    ("h1", "mem-hog", "bakeoff", "batch", None, "oom_under_blut", None),
    ("d1", "hpr-lint", "hpr", "ci", None, "same", {"passed": 37, "failed": 0, "ignored": 0}),
    ("a2", "blut-fast", "blut", "ci", None, "same", {"passed": 120, "failed": 0, "ignored": 1}),
]
SUBMIT = {"a1": 0, "b1": 20, "c1": 45, "h1": 60, "d1": 90, "a2": 120}
# (start s, end s, exit) per arm in repetition 1.
TIMES = {
    "W": {
        "a1": (0, 600, 0),
        "b1": (25, 900, 0),
        "c1": (600, 1200, 0),
        "h1": (61, 85, 0),
        "d1": (90, 1500, 0),
        "a2": (900, 1600, 0),
    },
    "B": {
        "a1": (0, 130, 143),
        "b1": (20, 800, 0),
        "c1": (130, 1000, 0),
        "h1": (60, 70, 1),
        "d1": (90, 1300, 0),
        "a2": (200, 780, 0),
    },
}
CHECKS = {
    "W": {
        "P1": {"p99_ms": 3.5, "p999_ms": 14.0, "janky_fraction": 0.004},
        "P2": {"cpu_some": 0.015, "memory_full": 0.001, "io_full": 0.012},
        "P3": {"cpu_some": 0.04, "memory_full": 0.002, "io_some": 0.07},
        "P4": {"p95_over_idle_median": 1.28, "p95_ms": 64.0},
        "P5": {"p95_over_idle_median": 1.9, "majflt_p95": 0},
        "P6": {"p99_ms": 22.0},
    },
    "B": {
        "P1": {"p99_ms": 1.2, "p999_ms": 5.0, "janky_fraction": 0.0},
        "P2": {"cpu_some": 0.004, "memory_full": 0.0005, "io_full": 0.003},
        "P3": {"cpu_some": 0.01, "memory_full": 0.001, "io_some": 0.02},
        "P4": {"p95_over_idle_median": 1.06, "p95_ms": 53.0},
        "P5": {"p95_over_idle_median": 1.3, "majflt_p95": 0},
        "P6": {"p99_ms": 9.0},
    },
}
METRICS = {
    "W": {"oom_kill_delta": 0, "oom_kill_planted": 0, "session_memory_full_avg10_peak": 0.4, "probe_memory_full_avg10_peak": 0.6,
          "swap_used_peak_kb": 400000, "wlat_p99_ms": 18.0, "pswpout_delta": 1200},
    "B": {"oom_kill_delta": 1, "oom_kill_planted": 1, "session_memory_full_avg10_peak": 0.1, "probe_memory_full_avg10_peak": 0.2,
          "swap_used_peak_kb": 380000, "wlat_p99_ms": 11.0, "pswpout_delta": 900},
}
BROKER = """\
[queue.slices]
ci = "ci.slice"
batch = "ci.slice"

[queue.class.ci]
cpu_weight = 20
io_weight = 20
mem_max = "12G"
cpu_quota_from_needs = false

[queue.class.batch]
cpu_weight = "idle"
io_weight = 10
mem_max = "16G"
swap_max = "1G"
cpu_quota_from_needs = false
"""


def limits(arm, cls, sub):
    if arm == "W":
        return f"run-{sub}.scope", {"Slice": "ci.slice", "MemoryMax": "infinity", "CPUWeight": "[not set]"}
    if cls == "ci":
        return f"blut-{sub}.service", {
            "Slice": "ci.slice",
            "MemoryMax": str(12 * GIB),
            "MemoryHigh": "infinity",
            "MemorySwapMax": "infinity",
            "CPUWeight": "20",
            "IOWeight": "20",
        }
    return f"blut-{sub}.service", {
        "Slice": "ci.slice",
        "MemoryMax": str(GIB),
        "MemoryHigh": "infinity",
        "MemorySwapMax": str(GIB),
        "CPUWeight": "100",
        "IOWeight": "10",
    }


def write_run(path, arm, rep, shift_s, checks_scale, data):
    times, checks_tab, metrics_tab = data
    os.makedirs(path, exist_ok=True)
    base = T0 + rep * 10_000_000
    recs = []
    for sub, job, project, cls, victim, expect, tests in SUBS:
        start, end, code = times[arm][sub]
        never = arm == "B" and victim is not None and rep == 2
        unit, lim = limits(arm, cls, sub)
        recs.append(
            {
                "schema": "blut.bakeoff-job/v1",
                "kind": "jobs",
                "arm": arm,
                "sub": sub,
                "job": job,
                "project": project,
                "class": cls,
                "commit": None,
                "generation": None,
                "victim_of": victim,
                "expect": expect,
                "submit_unix_ms": base + SUBMIT[sub] * 1000,
                "start_unix_ms": None if never else base + start * 1000,
                "end_unix_ms": base + (end + shift_s) * 1000,
                "exit": code,
                "timed_out": False,
                "tests": tests if code == 0 else None,
                "unit": None if never else unit,
                "cgroup": None if never else f"/user.slice/ci.slice/{unit}",
                "limits": None if never else lim,
                "driver_cpu_s": 0.3 if arm == "B" else 40.0,
            }
        )
    with open(os.path.join(path, "jobs.jsonl"), "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    checks = []
    for cid, val in checks_tab[arm].items():
        checks.append({"id": cid, "pass": True, "value": {k: round(v * checks_scale, 6) for k, v in val.items()}, "limit": {}})
    checks.append({"id": "P7", "pass": True, "value": {"app.slice": 0, "session.slice": 0}, "limit": {}})
    summary = {
        "schema": "blut.responsiveness/v1",
        "run": {
            "schema": "blut.resp-meta/v1",
            "id": f"fixture{rep}{arm}",
            "phases": "A L",
            "bakeoff": {
                "arm": arm,
                "rep": rep,
                "order": "ABBA",
                "smoke": False,
                "schedule": "schedule-ci4.toml",
                "schedule_sha256": SCHEDULE_SHA,
                "jobs_sha256": JOBS_SHA,
            },
        },
        "phases": [
            {"phase": "A", "kind": "idle", "gate": True, "verdict": "pass", "checks": []},
            {"phase": "L", "kind": "present", "gate": True, "verdict": "pass", "checks": checks},
        ],
        "verdict": "pass",
        "exit_code": 0,
    }
    with open(os.path.join(path, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
        f.write("\n")
    metrics = {"schema": "blut.bakeoff-metrics/v1", "phase": "L", "samples": 900, "wlat_probes": 450}
    metrics.update({k: (round(v * checks_scale, 6) if isinstance(v, float) else v) for k, v in metrics_tab[arm].items()})
    with open(os.path.join(path, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)
        f.write("\n")
    if arm == "B":
        with open(os.path.join(path, "broker.toml"), "w", encoding="utf-8") as f:
            f.write(f"# The candidate arm B ran with in repetition {rep}.\n" + BROKER)


def generate(out, variant="base"):
    if os.path.exists(out):
        shutil.rmtree(out)
    times, checks, metrics = copy.deepcopy((TIMES, CHECKS, METRICS))
    if variant == "base":
        # Small run-to-run differences in both arms.
        plan = {("W", 1): (0, 1.0), ("W", 2): (50, 1.02), ("B", 1): (0, 1.0), ("B", 2): (30, 1.03)}
    elif variant == "inside_spread":
        # blut runs the wrappers' timings and latencies; the wrappers' two
        # repetitions differ by 100 s, blut's median is 50 s lower.
        times["B"] = dict(times["W"])
        times["B"]["a1"] = (0, 130, 143)
        times["B"]["h1"] = (61, 70, 1)
        checks["B"] = checks["W"]
        metrics["B"] = dict(metrics["W"], oom_kill_delta=1, oom_kill_planted=1)
        plan = {("W", 1): (0, 1.0), ("W", 2): (100, 1.0), ("B", 1): (0, 1.0), ("B", 2): (0, 1.0)}
    else:
        raise SystemExit(f"unknown variant {variant}")
    for (arm, rep), (shift, scale) in plan.items():
        write_run(os.path.join(out, f"r{rep}-{arm}"), arm, rep, shift, scale, (times, checks, metrics))
    return out


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "runs")
    generate(out, sys.argv[2] if len(sys.argv) > 2 else "base")
