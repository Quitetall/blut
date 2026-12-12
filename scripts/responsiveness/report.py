#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Per-phase SLO verdicts for one responsiveness run.

Reads a run directory written by run.sh:

- ``phases.jsonl`` (``blut.resp-phase/v1``): one line per phase, with its kind
  (idle, present, away, return, overhead, drain), its window, whether it gates
  the verdict, and for a return phase the presence flips;
- ``probe.jsonl`` (``blut.resp-probe/v1``, probe.py) and ``samples.jsonl``
  (``blut.resp-sample/v1``, sample.py);
- ``meta.json`` (optional): what run.sh recorded about the host and the run;

and the thresholds in ``slo.toml`` (``--slo``; else the run's copy; else the
one beside this script). Writes ``summary.json`` (``blut.responsiveness/v1``)
and ``summary.md`` (a table for DISTRIBUTED_VALIDATION.md) to ``--out``.

Exit codes:
  0  every gated phase passed;
  1  an SLO failed in a gated phase;
  2  an input is missing, unreadable, truncated or of an unknown schema, or a
     gated phase was aborted (fails closed: never a pass);
  3  the host was not quiet: the idle baseline (phase kind ``idle``) itself
     broke a present-phase SLO, so no other number of the run means anything.

Stall shares come from deltas of the PSI ``total`` counters, which are exact
over a window; the ``avg10`` values are kept only to calibrate rule
thresholds. Tick percentiles merge the probe's log-bucket histograms, so a
phase's p99 is the p99 of all its ticks, rounded up to a bucket edge (about
9% wide) and capped at the exact maximum.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys

try:
    import tomllib
except ImportError:  # pragma: no cover - Python < 3.11
    tomllib = None

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from probe import SCHEMA as PROBE_SCHEMA  # noqa: E402
from probe import hist_percentile  # noqa: E402
from sample import SCHEMA as SAMPLE_SCHEMA  # noqa: E402

SUMMARY_SCHEMA = "blut.responsiveness/v1"
PHASE_SCHEMA = "blut.resp-phase/v1"
SLO_SCHEMA = "blut.resp-slo/v1"
KINDS = ("idle", "present", "away", "return", "overhead", "drain")

# Every key slo.toml may hold, by table. An unknown key is refused.
SLO_KEYS = {
    "": {"schema"},
    "coverage": {"min_fraction"},
    "present": {
        "p1_tick_p99_ms",
        "p1_tick_p999_ms",
        "p1_janky_ms",
        "p1_janky_max_fraction",
        "p2_session_cpu_some",
        "p2_session_memory_full",
        "p2_session_io_full",
        "p3_probe_cpu_some",
        "p3_probe_memory_full",
        "p3_probe_io_some",
        "p4_burst_p95_over_idle_median",
        "p5_mem_p95_over_idle_median",
        "p5_mem_majflt_p95",
        "p6_io_p99_ms",
        "p7_oom_kills",
        "p7_slices",
    },
    "away": {
        "u1_busy_min",
        "u1_settle_s",
        "u2_idle_busy_below",
        "u2_max_fraction",
        "u2_queue_max_age_s",
        "u3_busy",
        "u3_within_s",
        "u4_oom_kills",
    },
    "return": {"r1_within_s", "r1_hold_s"},
    "overhead": {"o1_blut_cpu_max_core_fraction", "o1_gpu_probes_per_interval", "o1_interval_s"},
}


class InputError(Exception):
    """Missing, unreadable, truncated or foreign input: exit 2."""


# ---------------------------------------------------------------- helpers


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: str, schema: str) -> list:
    """Every line of a JSONL file, each an object of ``schema``.

    A missing file, a line that is not JSON (a truncated last line included),
    or a line of another schema raises InputError.
    """
    if not os.path.isfile(path):
        raise InputError(f"{path}: missing")
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except (OSError, UnicodeDecodeError) as e:
        raise InputError(f"{path}: unreadable: {e}") from None
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            raise InputError(f"{path}:{i}: not JSON (truncated?)") from None
        if not isinstance(rec, dict):
            raise InputError(f"{path}:{i}: not an object")
        if rec.get("schema") != schema:
            raise InputError(f"{path}:{i}: unknown schema {rec.get('schema')!r} (expected {schema})")
        out.append(rec)
    if text and not text.endswith("\n"):
        raise InputError(f"{path}: the last line has no newline (truncated)")
    if not out:
        raise InputError(f"{path}: empty")
    return out


def load_slo(path: str) -> dict:
    if tomllib is None:
        raise InputError("slo.toml needs Python 3.11+ (tomllib)")
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except OSError as e:
        raise InputError(f"{path}: unreadable: {e}") from None
    except ValueError as e:
        raise InputError(f"{path}: not TOML: {e}") from None
    if data.get("schema") != SLO_SCHEMA:
        raise InputError(f"{path}: unknown schema {data.get('schema')!r} (expected {SLO_SCHEMA})")
    for key, value in data.items():
        if isinstance(value, dict):
            if key not in SLO_KEYS:
                raise InputError(f"{path}: unknown table [{key}]")
            for sub in value:
                if sub not in SLO_KEYS[key]:
                    raise InputError(f"{path}: unknown key '{sub}' in [{key}]")
        elif key not in SLO_KEYS[""]:
            raise InputError(f"{path}: unknown key '{key}'")
    for table, keys in SLO_KEYS.items():
        if not table:
            continue
        missing = keys - set(data.get(table, {}))
        if missing:
            raise InputError(f"{path}: [{table}] lacks {sorted(missing)}")
    return data


def pct(values: list, q: float) -> float:
    """Nearest-rank quantile; ``q`` in 0..1."""
    s = sorted(values)
    return s[max(0, math.ceil(q * len(s)) - 1)]


def median(values: list) -> float:
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def check(cid: str, ok: bool, value, limit, detail: str = "") -> dict:
    return {"id": cid, "pass": bool(ok), "value": value, "limit": limit, "detail": detail}


# ---------------------------------------------------------------- phase data


class Phase:
    def __init__(self, rec: dict, probe: list, samples: list, slo: dict):
        self.rec = rec
        self.name = str(rec["phase"])
        self.kind = rec["kind"]
        self.start = int(rec["start_unix_ms"])
        self.end = int(rec["end_unix_ms"])
        self.gate = bool(rec.get("gate", True))
        self.seconds = (self.end - self.start) / 1000
        self.probe = [p for p in probe if self.start < p["t_unix_ms"] <= self.end]
        self.samples = [s for s in samples if self.start <= s["t_unix_ms"] <= self.end]
        self.all_samples = samples
        self.min_fraction = float(slo["coverage"]["min_fraction"])

    def require_coverage(self, probe=True, samples=True):
        want = math.floor(self.seconds * self.min_fraction)
        if probe and len(self.probe) < want:
            raise InputError(
                f"phase {self.name}: {len(self.probe)} probe line(s) for {self.seconds:g}s "
                f"(at least {want} needed): truncated"
            )
        if samples and len(self.samples) < want:
            raise InputError(
                f"phase {self.name}: {len(self.samples)} sample(s) for {self.seconds:g}s "
                f"(at least {want} needed): truncated"
            )

    # -- probe statistics

    def tick_stats(self, lines=None) -> dict:
        lines = self.probe if lines is None else lines
        hist: dict = {}
        mx = 0.0
        for p in lines:
            tick = p["tick"]
            for b, n in tick["hist"].items():
                hist[b] = hist.get(b, 0) + n
            mx = max(mx, float(tick["max_us"]))
        return {
            "ticks": sum(hist.values()),
            "seconds": len(lines),
            "p50_ms": round(hist_percentile(hist, 0.50, mx) / 1000, 3),
            "p99_ms": round(hist_percentile(hist, 0.99, mx) / 1000, 3),
            "p999_ms": round(hist_percentile(hist, 0.999, mx) / 1000, 3),
            "max_ms": round(mx / 1000, 3),
            "missed": sum(int(p["tick"]["missed"]) for p in lines),
        }

    def janky_fraction(self, janky_ms: float, lines=None) -> float:
        lines = self.probe if lines is None else lines
        if not lines:
            return 0.0
        return sum(1 for p in lines if float(p["tick"]["max_us"]) > janky_ms * 1000) / len(lines)

    def events(self, kind: str, key: str) -> list:
        return [float(ev[key]) for p in self.probe for ev in p[kind]]

    # -- sample statistics

    def cgroup_pair(self, name: str, need: str):
        """The first and last samples in the window that have cgroup ``name``."""
        have = [s for s in self.samples if not (s.get("cgroups", {}).get(name) or {"absent": True}).get("absent")]
        if len(have) < 2:
            raise InputError(f"phase {self.name}: cgroup {name} absent from the samples (needed for {need})")
        return have[0], have[-1]

    def stall_share(self, name: str, resource: str, kind: str, need: str) -> float:
        first, last = self.cgroup_pair(name, need)
        try:
            t0 = first["cgroups"][name]["psi"][resource][kind]["total"]
            t1 = last["cgroups"][name]["psi"][resource][kind]["total"]
        except (KeyError, TypeError):
            raise InputError(f"phase {self.name}: {name} has no {resource} {kind} PSI (needed for {need})") from None
        span_us = (last["t_unix_ms"] - first["t_unix_ms"]) * 1000
        if span_us <= 0:
            raise InputError(f"phase {self.name}: one sample of {name} cannot give a share")
        return (t1 - t0) / span_us

    def oom_kills(self, names: list, need: str) -> dict:
        out = {}
        for name in names:
            first, last = self.cgroup_pair(name, need)
            try:
                a = first["cgroups"][name]["memory_events"]["oom_kill"]
                b = last["cgroups"][name]["memory_events"]["oom_kill"]
            except (KeyError, TypeError):
                raise InputError(f"phase {self.name}: {name} has no memory.events (needed for {need})") from None
            out[name] = b - a
        return out

    def busy_series(self) -> list:
        """(end time in ms, busy fraction) for each pair of consecutive samples."""
        out = []
        prev = None
        for s in self.samples:
            stat = s.get("stat")
            if not isinstance(stat, dict):
                raise InputError(f"phase {self.name}: a sample lacks /proc/stat")
            if prev is not None:
                dt = stat["total"] - prev["total"]
                if dt > 0:
                    out.append((s["t_unix_ms"], (stat["busy"] - prev["busy"]) / dt))
            prev = stat
        if not out:
            raise InputError(f"phase {self.name}: too few samples for CPU busy time")
        return out

    def busy_between(self, t_from: int) -> float:
        rows = [s for s in self.samples if s["t_unix_ms"] >= t_from and isinstance(s.get("stat"), dict)]
        if len(rows) < 2:
            raise InputError(f"phase {self.name}: too few samples after the settle time")
        a, b = rows[0]["stat"], rows[-1]["stat"]
        return (b["busy"] - a["busy"]) / max(1, b["total"] - a["total"])

    def vm_delta(self, key: str):
        a = (self.samples[0].get("vmstat") or {}).get(key)
        b = (self.samples[-1].get("vmstat") or {}).get(key)
        if a is None or b is None:
            return None
        return b - a


# ---------------------------------------------------------------- checks


def present_checks(ph: Phase, slo: dict, base: dict, relative: bool) -> list:
    s = slo["present"]
    ph.require_coverage()
    out = []
    t = ph.tick_stats()
    janky = ph.janky_fraction(s["p1_janky_ms"])
    out.append(
        check(
            "P1",
            t["p99_ms"] <= s["p1_tick_p99_ms"]
            and t["p999_ms"] <= s["p1_tick_p999_ms"]
            and janky <= s["p1_janky_max_fraction"],
            {"p99_ms": t["p99_ms"], "p999_ms": t["p999_ms"], "janky_fraction": round(janky, 4)},
            {
                "p99_ms": s["p1_tick_p99_ms"],
                "p999_ms": s["p1_tick_p999_ms"],
                "janky_fraction": s["p1_janky_max_fraction"],
            },
            f"{t['ticks']} ticks over {t['seconds']}s, max {t['max_ms']} ms",
        )
    )
    sess = {
        "cpu_some": ph.stall_share("session.slice", "cpu", "some", "P2"),
        "memory_full": ph.stall_share("session.slice", "memory", "full", "P2"),
        "io_full": ph.stall_share("session.slice", "io", "full", "P2"),
    }
    lim2 = {
        "cpu_some": s["p2_session_cpu_some"],
        "memory_full": s["p2_session_memory_full"],
        "io_full": s["p2_session_io_full"],
    }
    out.append(check("P2", all(sess[k] <= lim2[k] for k in sess), rounded(sess), lim2, "session.slice stall share"))
    probe = {
        "cpu_some": ph.stall_share("probe", "cpu", "some", "P3"),
        "memory_full": ph.stall_share("probe", "memory", "full", "P3"),
        "io_some": ph.stall_share("probe", "io", "some", "P3"),
    }
    lim3 = {
        "cpu_some": s["p3_probe_cpu_some"],
        "memory_full": s["p3_probe_memory_full"],
        "io_some": s["p3_probe_io_some"],
    }
    out.append(
        check(
            "P3",
            all(probe[k] <= lim3[k] for k in probe),
            rounded(probe),
            lim3,
            "the probe unit (app.slice) stall share",
        )
    )
    if relative:
        bursts = ph.events("burst", "wall_ms")
        if not bursts:
            raise InputError(f"phase {ph.name}: no burst events (needed for P4)")
        stretch = pct(bursts, 0.95) / base["burst_median_ms"]
        out.append(
            check(
                "P4",
                stretch <= s["p4_burst_p95_over_idle_median"],
                {"p95_over_idle_median": round(stretch, 3), "p95_ms": pct(bursts, 0.95)},
                {"p95_over_idle_median": s["p4_burst_p95_over_idle_median"]},
                f"idle median {base['burst_median_ms']} ms",
            )
        )
        mem = ph.events("mem", "ms")
        faults = ph.events("mem", "majflt")
        if not mem:
            raise InputError(f"phase {ph.name}: no mem-retouch events (needed for P5)")
        ratio = pct(mem, 0.95) / base["mem_median_ms"]
        fp95 = pct(faults, 0.95)
        out.append(
            check(
                "P5",
                ratio <= s["p5_mem_p95_over_idle_median"] and fp95 <= s["p5_mem_majflt_p95"],
                {"p95_over_idle_median": round(ratio, 3), "majflt_p95": fp95},
                {"p95_over_idle_median": s["p5_mem_p95_over_idle_median"], "majflt_p95": s["p5_mem_majflt_p95"]},
                f"idle median {base['mem_median_ms']} ms",
            )
        )
    io = ph.events("io", "ms")
    if not io:
        raise InputError(f"phase {ph.name}: no io events (needed for P6)")
    p99 = pct(io, 0.99)
    out.append(
        check("P6", p99 <= s["p6_io_p99_ms"], {"p99_ms": p99}, {"p99_ms": s["p6_io_p99_ms"]}, f"{len(io)} io probes")
    )
    out.append(p7(ph, slo))
    return out


def p7(ph: Phase, slo: dict) -> dict:
    s = slo["present"]
    kills = ph.oom_kills(list(s["p7_slices"]), "P7")
    return check("P7", sum(kills.values()) <= s["p7_oom_kills"], kills, {"oom_kills": s["p7_oom_kills"]})


def rounded(d: dict) -> dict:
    return {k: round(v, 5) for k, v in d.items()}


def away_checks(ph: Phase, slo: dict) -> list:
    s = slo["away"]
    ph.require_coverage(probe=False)
    out = []
    settle = ph.start + int(s["u1_settle_s"] * 1000)
    busy = ph.busy_between(settle)
    out.append(
        check(
            "U1",
            busy >= s["u1_busy_min"],
            {"busy": round(busy, 4)},
            {"busy_min": s["u1_busy_min"]},
            f"from {s['u1_settle_s']}s after the flip",
        )
    )
    series = ph.busy_series()
    # The last queue read before the phase counts for its first seconds.
    queue = [(q["t_unix_ms"], q["queue"]) for q in ph.all_samples if "queue" in q and q["t_unix_ms"] <= ph.end]
    if not queue:
        raise InputError(f"phase {ph.name}: no queue samples (needed for U2)")
    max_age = int(s["u2_queue_max_age_s"] * 1000)
    idle_with_work = 0
    for t, b in series:
        latest = [(qt, q) for qt, q in queue if qt <= t]
        if not latest or t - latest[-1][0] > max_age:
            raise InputError(
                f"phase {ph.name}: no queue sample within {s['u2_queue_max_age_s']}s of t={t} (needed for U2)"
            )
        q = latest[-1][1]
        if "error" in q:
            raise InputError(f"phase {ph.name}: queue read failed: {q['error']} (needed for U2)")
        if b < s["u2_idle_busy_below"] and int(q.get("held_capacity_only", 0)) > 0:
            idle_with_work += 1
    frac = idle_with_work / len(series)
    out.append(
        check(
            "U2",
            frac <= s["u2_max_fraction"],
            {"idle_with_work_fraction": round(frac, 4), "seconds": idle_with_work},
            {"max_fraction": s["u2_max_fraction"]},
            f"busy below {s['u2_idle_busy_below']} with work held only by capacity or queue order",
        )
    )
    ramp = next(((t - ph.start) / 1000 for t, b in series if b >= s["u3_busy"]), None)
    out.append(
        check(
            "U3",
            ramp is not None and ramp <= s["u3_within_s"],
            {"seconds_to_busy": ramp},
            {"within_s": s["u3_within_s"]},
            f"busy reaches {s['u3_busy']}",
        )
    )
    kills = ph.vm_delta("oom_kill")
    if kills is None:
        raise InputError(f"phase {ph.name}: /proc/vmstat oom_kill missing (needed for U4)")
    swapin = ph.vm_delta("pswpin")
    rate = None if swapin is None else round(swapin / max(ph.seconds, 1), 3)
    out.append(
        check(
            "U4",
            kills <= s["u4_oom_kills"],
            {"oom_kills": kills, "swap_in_pages_per_s": rate},
            {"oom_kills": s["u4_oom_kills"]},
        )
    )
    return out


def return_checks(ph: Phase, slo: dict) -> list:
    s = slo["return"]
    p = slo["present"]
    flips = [f for f in ph.rec.get("flips") or [] if f.get("to") == "present"]
    if not flips:
        raise InputError(f"phase {ph.name}: a return phase without a flip to present")
    out = []
    for i, flip in enumerate(flips, 1):
        lo = int(flip["unix_ms"]) + int(s["r1_within_s"] * 1000)
        hi = lo + int(s["r1_hold_s"] * 1000)
        lines = [x for x in ph.probe if lo < x["t_unix_ms"] <= hi]
        want = math.floor(s["r1_hold_s"] * ph.min_fraction)
        if len(lines) < want:
            raise InputError(
                f"phase {ph.name}: flip {i}: {len(lines)} probe line(s) in the R1 window (at least {want} needed)"
            )
        t = ph.tick_stats(lines)
        janky = ph.janky_fraction(p["p1_janky_ms"], lines)
        ok = (
            t["p99_ms"] <= p["p1_tick_p99_ms"]
            and t["p999_ms"] <= p["p1_tick_p999_ms"]
            and janky <= p["p1_janky_max_fraction"]
        )
        out.append(
            check(
                "R1",
                ok,
                {"flip": i, "p99_ms": t["p99_ms"], "p999_ms": t["p999_ms"], "janky_fraction": round(janky, 4)},
                {"within_s": s["r1_within_s"], "hold_s": s["r1_hold_s"], "p99_ms": p["p1_tick_p99_ms"]},
                f"P1 from {s['r1_within_s']}s to {s['r1_within_s'] + s['r1_hold_s']}s after flip {i}",
            )
        )
    out.append(p7(ph, slo))
    return out


def overhead_checks(ph: Phase, slo: dict) -> list:
    s = slo["overhead"]
    ph.require_coverage(probe=False)
    first, last = ph.cgroup_pair("drivers", "O1")
    try:
        used = last["cgroups"]["drivers"]["cpu_usage_usec"] - first["cgroups"]["drivers"]["cpu_usage_usec"]
    except KeyError:
        raise InputError(f"phase {ph.name}: the drivers slice has no cpu.stat (needed for O1)") from None
    span = (last["t_unix_ms"] - first["t_unix_ms"]) * 1000
    core = used / span
    seen = set()
    for x in ph.samples:
        for key, at in (x.get("readings_at_ms") or {}).items():
            if at is not None:
                seen.add((key, at))
    refreshes = len(seen)
    execs = 0
    counts = [x.get("exec_count") for x in ph.samples if isinstance(x.get("exec_count"), dict)]
    if counts:
        execs = max(sum(counts[-1].values()) - sum(counts[0].values()), 0)
    runs = max(refreshes, execs)
    intervals = math.floor(ph.seconds / s["o1_interval_s"]) + 1
    allowed = intervals * s["o1_gpu_probes_per_interval"]
    return [
        check(
            "O1",
            core <= s["o1_blut_cpu_max_core_fraction"] and runs <= allowed,
            {"blut_cpu_core_fraction": round(core, 5), "gpu_probe_runs": runs},
            {"blut_cpu_core_fraction": s["o1_blut_cpu_max_core_fraction"], "gpu_probe_runs": allowed},
            f"{refreshes} readings refreshes, {execs} nvidia-smi processes seen",
        )
    ]


# ---------------------------------------------------------------- main


def evaluate(run_dir: str, slo_path: str, only=None) -> tuple:
    """(summary dict, exit code). Raises InputError for exit 2."""
    slo = load_slo(slo_path)
    paths = {name: os.path.join(run_dir, name) for name in ("phases.jsonl", "probe.jsonl", "samples.jsonl")}
    phases = read_jsonl(paths["phases.jsonl"], PHASE_SCHEMA)
    probe = read_jsonl(paths["probe.jsonl"], PROBE_SCHEMA)
    samples = read_jsonl(paths["samples.jsonl"], SAMPLE_SCHEMA)
    probe.sort(key=lambda p: p["t_unix_ms"])
    samples.sort(key=lambda s: s["t_unix_ms"])
    meta = None
    meta_path = os.path.join(run_dir, "meta.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
        except (OSError, ValueError) as e:
            raise InputError(f"{meta_path}: unreadable: {e}") from None
    objs = []
    names = set()
    for rec in phases:
        for key in ("phase", "kind", "start_unix_ms", "end_unix_ms"):
            if key not in rec:
                raise InputError(f"phases.jsonl: a phase lacks '{key}'")
        if rec["kind"] not in KINDS:
            raise InputError(f"phases.jsonl: phase {rec['phase']}: unknown kind {rec['kind']!r}")
        if rec["phase"] in names:
            raise InputError(f"phases.jsonl: phase {rec['phase']} appears twice")
        names.add(rec["phase"])
        objs.append(Phase(rec, probe, samples, slo))
    planned = str((meta or {}).get("phases") or "").split()
    unrecorded = [p for p in planned if p not in names]
    if unrecorded:
        raise InputError(f"phases.jsonl: planned phase(s) {unrecorded} were never recorded (the run stopped early)")
    if only:
        unknown = set(only) - names
        if unknown:
            raise InputError(f"--phases names phase(s) the run lacks: {sorted(unknown)}")
    idle = [p for p in objs if p.kind == "idle"]
    if not idle:
        raise InputError("phases.jsonl: no idle phase (arm A), so there is no baseline")
    base_ph = idle[0]
    base_ph.require_coverage()
    bursts = base_ph.events("burst", "wall_ms")
    mems = base_ph.events("mem", "ms")
    if not bursts or not mems:
        raise InputError(f"phase {base_ph.name}: the idle baseline has no burst or mem events")
    base = {"burst_median_ms": median(bursts), "mem_median_ms": median(mems)}
    results = []
    for ph in objs:
        gated = (ph.name in only) if only else ph.gate
        entry = {
            "phase": ph.name,
            "kind": ph.kind,
            "start_unix_ms": ph.start,
            "end_unix_ms": ph.end,
            "seconds": ph.seconds,
            "gate": gated,
            "probe_lines": len(ph.probe),
            "samples": len(ph.samples),
        }
        if ph.rec.get("aborted"):
            if gated:
                raise InputError(f"phase {ph.name} was aborted: {ph.rec['aborted']}")
            entry.update(verdict="aborted", checks=[], aborted=ph.rec["aborted"])
            results.append(entry)
            continue
        if ph.kind == "idle":
            checks = present_checks(ph, slo, base, relative=False)
        elif ph.kind == "present":
            checks = present_checks(ph, slo, base, relative=True)
        elif ph.kind == "away":
            checks = away_checks(ph, slo)
        elif ph.kind == "return":
            checks = return_checks(ph, slo)
        elif ph.kind == "overhead":
            checks = overhead_checks(ph, slo)
        else:
            checks = []
        if ph.kind in ("idle", "present") and ph.probe:
            entry["tick"] = ph.tick_stats()
        entry["checks"] = checks
        entry["verdict"] = "pass" if all(c["pass"] for c in checks) else "fail"
        results.append(entry)
    quiet = all(r["verdict"] == "pass" for r in results if r["kind"] == "idle")
    failed = [r["phase"] for r in results if r["gate"] and r["verdict"] == "fail"]
    if not quiet:
        verdict, code = "not_quiet", 3
    elif failed:
        verdict, code = "fail", 1
    else:
        verdict, code = "pass", 0
    summary = {
        "schema": SUMMARY_SCHEMA,
        "run": meta,
        "slo": {"path": os.path.abspath(slo_path), "sha256": sha256_file(slo_path), "values": slo},
        "inputs": {
            name: {"sha256": sha256_file(path), "lines": n}
            for (name, path), n in zip(paths.items(), (len(phases), len(probe), len(samples)), strict=True)
        },
        "baseline": base,
        "phases": results,
        "gated": [r["phase"] for r in results if r["gate"]],
        "failed": failed,
        "verdict": verdict,
        "exit_code": code,
    }
    return summary, code


def markdown(summary: dict) -> str:
    rows = ["| Phase | Kind | Check | Value | Limit | Verdict |", "|---|---|---|---|---|---|"]
    for ph in summary["phases"]:
        gate = "" if ph["gate"] else " (not gated)"
        if not ph["checks"]:
            rows.append(f"| {ph['phase']} | {ph['kind']}{gate} | - | - | - | {ph['verdict']} |")
        for c in ph["checks"]:
            value = ", ".join(f"{k} {v}" for k, v in c["value"].items()) if isinstance(c["value"], dict) else c["value"]
            limit = ", ".join(f"{k} {v}" for k, v in c["limit"].items()) if isinstance(c["limit"], dict) else c["limit"]
            rows.append(
                f"| {ph['phase']} | {ph['kind']}{gate} | {c['id']} | {value} | {limit} | {'pass' if c['pass'] else 'FAIL'} |"
            )
    rows.append("")
    rows.append(f"Verdict: **{summary['verdict']}** (exit {summary['exit_code']}).")
    return "\n".join(rows) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True, help="the run directory")
    p.add_argument("--slo", help="slo.toml (default: the run's copy, else the one beside this script)")
    p.add_argument("--phases", help="comma list of phases to gate on (default: those marked gate)")
    p.add_argument("--out", help="where summary.json and summary.md go (default: the run directory)")
    args = p.parse_args(argv)
    slo = args.slo
    if not slo:
        copy = os.path.join(args.run, "slo.toml")
        slo = copy if os.path.exists(copy) else os.path.join(HERE, "slo.toml")
    only = [x for x in args.phases.split(",") if x] if args.phases else None
    try:
        summary, code = evaluate(args.run, slo, only)
    except InputError as e:
        print(f"report: {e}", file=sys.stderr)
        print("report: incomplete input; this run proves nothing (exit 2)", file=sys.stderr)
        return 2
    out = args.out or args.run
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
        f.write("\n")
    table = markdown(summary)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(table)
    sys.stdout.write(table)
    if code == 3:
        print("report: the idle baseline broke the SLO: the host was not quiet (exit 3)", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
