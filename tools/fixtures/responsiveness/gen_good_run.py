#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Write the good-run fixture of tools/test_responsiveness_report.py.

A synthetic, deterministic run of every phase kind, short enough to commit:
its slo.toml keeps the default thresholds and shortens only the time windows,
and its samples carry only the fields report.py reads.
Every SLO passes in the gated phases; phase B (not gated) breaks P1, which
must not fail the run. The test plants each violation by changing a copy.

    python3 tools/fixtures/responsiveness/gen_good_run.py [OUT_DIR]

The test checks the committed files equal this script's output.
"""

import json
import os
import sys

T0 = 1_800_000_000_000  # unix ms
# (phase, kind, gate, start s, end s)
PHASES = [
    ("A", "idle", True, 0, 12),
    ("B", "present", False, 12, 22),
    ("C", "present", True, 22, 34),
    ("D", "away", True, 34, 49),
    ("E", "return", True, 49, 61),
    ("O", "overhead", True, 61, 71),
    ("F", "drain", False, 71, 73),
]
FLIP_S = 50  # the flip to present in E
END_S = 73

SLO = """\
# SPDX-License-Identifier: AGPL-3.0-or-later
# The default thresholds (scripts/responsiveness/slo.toml) with short windows.
schema = "blut.resp-slo/v1"

[coverage]
min_fraction = 0.9

[present]
p1_tick_p99_ms = 4.0
p1_tick_p999_ms = 16.0
p1_janky_ms = 33.0
p1_janky_max_fraction = 0.01
p2_session_cpu_some = 0.02
p2_session_memory_full = 0.005
p2_session_io_full = 0.02
p3_probe_cpu_some = 0.05
p3_probe_memory_full = 0.01
p3_probe_io_some = 0.10
p4_burst_p95_over_idle_median = 1.3
p5_mem_p95_over_idle_median = 2.0
p5_mem_majflt_p95 = 0
p6_io_p99_ms = 25.0
p7_oom_kills = 0
p7_slices = ["app.slice", "session.slice"]

[away]
u1_busy_min = 0.90
u1_settle_s = 5
u2_idle_busy_below = 0.80
u2_max_fraction = 0.05
u2_queue_max_age_s = 15
u3_busy = 0.90
u3_within_s = 5
u4_oom_kills = 0

[return]
r1_within_s = 2
r1_hold_s = 6

[overhead]
o1_blut_cpu_max_core_fraction = 0.01
o1_gpu_probes_per_interval = 1
o1_interval_s = 5
"""


def phase_at(sec):
    for name, kind, _gate, start, end in PHASES:
        if start <= sec < end:
            return name, kind
    return "F", "drain"


def tick(late_us, max_us, n=250):
    """A second of ticks: all in late_us's bucket but one at max_us."""
    from_probe = os.path.join(os.path.dirname(__file__), "..", "..", "..", "scripts", "responsiveness")
    sys.path.insert(0, os.path.abspath(from_probe))
    from probe import summarize_ticks  # noqa: E402

    values = [late_us] * (n - 1) + [max_us]
    return summarize_ticks(values, [v + 500 for v in values], 0)


def probe_lines():
    out = []
    for sec in range(END_S):
        name, kind = phase_at(sec)
        if name == "B":
            t = tick(3000, 45000) if sec % 2 else tick(6000, 9000)  # janky: B breaks P1
        elif name == "C" or (name == "E" and sec >= FLIP_S):
            t = tick(400, 2500)
        else:
            t = tick(120, 900)
        burst = []
        if sec % 2 == 0:
            burst = [{"wall_ms": 50.0 if name == "A" else 56.0, "cpu_ms": 49.9}]
        mem = []
        if sec % 4 == 1:
            mem = [{"ms": 30.0 if name == "A" else 42.0, "majflt": 0, "minflt": 0, "first": sec == 1}]
        io = []
        if sec % 2 == 1:
            io = [{"ms": 1.5 if name == "A" else 4.0, "write_ms": 1.2, "read_ms": 0.3}]
        out.append(
            {
                "schema": "blut.resp-probe/v1",
                "id": "fixture",
                "seq": sec,
                "t_unix_ms": T0 + (sec + 1) * 1000,
                "interval_ms": 1000,
                "tick": t,
                "burst": burst,
                "mem": mem,
                "io": io,
                "burst_iters": 1000000,
                "burst_cal_ms": 50.0,
                "mem_bytes": 1073741824,
            }
        )
    return out


def psi(some_total, full_total):
    # sample.py also records avg60 and avg300; report.py reads only total.
    return {"some": {"avg10": 0.0, "total": some_total}, "full": {"avg10": 0.0, "total": full_total}}


def cgroup(k, rates=None, usage_rate=None, events=False, flags=None):
    """A cgroup at second k whose stall totals grow by ``rates`` (cpu, memory, io) us per second."""
    out = dict(flags or {})
    if rates:
        cpu_rate, mem_rate, io_rate = rates
        out["psi"] = {
            "cpu": psi(10_000_000 + k * cpu_rate, 5_000_000 + k * cpu_rate // 2),
            "memory": psi(2_000_000 + k * mem_rate, 1_000_000 + k * mem_rate // 2),
            "io": psi(3_000_000 + k * io_rate, 2_000_000 + k * io_rate // 2),
        }
    if usage_rate is not None:
        out["cpu_usage_usec"] = 50_000_000 + k * usage_rate
    if events:
        out["memory_events"] = {"high": 0, "max": 0, "oom": 0, "oom_kill": 0}
    return out


BUSY = {"A": 0.05, "B": 0.70, "C": 0.60, "D": 0.95, "E": 0.70, "O": 0.01, "F": 0.02}


def sample_lines():
    out = []
    busy = 0
    total = 0
    for k in range(END_S + 1):
        name, kind = phase_at(k)
        if k:
            prev_name, _ = phase_at(k - 1)
            rate = BUSY[prev_name]
            if prev_name == "D" and k - 1 < 34 + 2:
                rate = 0.85  # the ramp: below 90% for the first two seconds
            busy += int(3200 * rate)
            total += 3200
        line = {
            "schema": "blut.resp-sample/v1",
            "seq": k,
            "t_unix_ms": T0 + k * 1000,
            "cgroups": {
                "session.slice": cgroup(k, (1_000, 200, 2_000), events=True),
                "app.slice": cgroup(k, events=True, flags={"contaminated": True}),
                "probe": cgroup(k, (5_000, 0, 10_000)),
                "drivers": cgroup(k, usage_rate=2_000),
            },
            "stat": {"busy": busy, "total": total},
            "vmstat": {"pswpin": 100, "oom_kill": 3},
            "readings_at_ms": {"gpu_largest_proc_mib": T0 + (k // 5) * 5000},
        }
        if k % 5 == 0:
            line["queue"] = {"jobs": 3, "held_capacity_only": 2}
        out.append(line)
    return out


def phase_lines():
    out = []
    for name, kind, gate, start, end in PHASES:
        flips = [{"to": "present", "unix_ms": T0 + FLIP_S * 1000}] if kind == "return" else []
        out.append(
            {
                "schema": "blut.resp-phase/v1",
                "phase": name,
                "kind": kind,
                "gate": gate,
                "start_unix_ms": T0 + start * 1000,
                "end_unix_ms": T0 + end * 1000,
                "flips": flips,
                "aborted": None,
            }
        )
    return out


def write(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    files = {
        "phases.jsonl": phase_lines(),
        "probe.jsonl": probe_lines(),
        "samples.jsonl": sample_lines(),
    }
    for name, lines in files.items():
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as f:
            for line in lines:
                f.write(json.dumps(line, separators=(",", ":"), sort_keys=True) + "\n")
    with open(os.path.join(out_dir, "slo.toml"), "w", encoding="utf-8") as f:
        f.write(SLO)
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"schema": "blut.resp-meta/v1", "id": "fixture", "commit": "fixture"}, f, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    write(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "good-run"))
