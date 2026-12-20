#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A scripted renderer's frame pacing: frame times and missed deadlines.

The participation proof (docs/BAKEOFF.md, "Participation") asks whether the
owner could play a game at a decent frame rate while blut runs CI under the
``present`` profile. Nobody plays during the run, so this stands in for the
game: a frame loop paced to a display refresh (``--hz``, 60 or 144), each
frame a fixed CPU workload calibrated at start to ``--work-fraction`` of the
frame budget (``--work-iters`` pins it).

Why a CPU loop and not a GL or Vulkan renderer: the bake-off may not touch
the GPU (any GPU launch needs the owner's go), and a headless GL context on
this desktop would land on the same GPU the owner's games use. What the
profile has to protect is the CPU and memory the game's main thread needs to
make its deadline; the GPU side is PT-GPU's (P7). The loop measures exactly
that: when the CPU cap on blut's slice holds, the frame thread gets the CPU
it needs and makes its deadlines; when it does not, frames slip.

The model is a vsync'd, double-buffered game loop. Deadlines are
``t0 + k * period``. A frame starts at a deadline (the loop sleeps until it),
does its work, and is ready at ``r``. It is shown at the first deadline at or
after ``r``; every deadline it passed while not ready is a missed frame (the
previous one stayed on screen). The frame time is ``r`` minus the previous
frame's ``r``, the number a frame-time overlay shows.

``run`` prints a header line and then one line per second (schema
``blut.frametime/v1``): the second's frame times (ms, 3 decimals), its
deadlines and missed deadlines, and the largest wake-up lateness.
SIGTERM or SIGINT ends it cleanly. ``summarize FILE [--phases PHASES]``
folds a file, per phase of a run's ``phases.jsonl`` (or whole), into frame-time
p50, p95 and p99, the missed fraction and the frame count. ``check FILE``
validates a file (every field on every line, at least one window).

Stdlib only. Exit codes: 0 done; 2 bad input.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import signal
import sys
import time

SCHEMA = "blut.frametime/v1"
HEADER_FIELDS = ("schema", "kind", "id", "hz", "period_ms", "work_fraction", "work_iters", "work_cal_ms", "t_unix_ms")
WINDOW_FIELDS = ("schema", "kind", "seq", "t_unix_ms", "frames_ms", "deadlines", "missed", "wake_late_max_ms")


class InputError(Exception):
    """A file that should parse does not: exit 2."""


# ---------------------------------------------------------------- the loop


def burn(iters: int) -> int:
    """A fixed CPU workload: an LCG, no allocation, no syscalls."""
    x = 1
    for _ in range(iters):
        x = (x * 1103515245 + 12345) & 0xFFFFFFFF
    return x


def calibrate(target_ms: float, trials: int = 5) -> tuple:
    """Iterations of ``burn`` that take ``target_ms``: the median of ``trials``."""
    probe = 20000
    rates = []
    for _ in range(trials):
        t = time.perf_counter()
        burn(probe)
        dt = (time.perf_counter() - t) * 1000.0
        rates.append(probe / max(dt, 1e-6))
    rates.sort()
    rate = rates[len(rates) // 2]
    iters = max(1, int(rate * target_ms))
    t = time.perf_counter()
    burn(iters)
    return iters, (time.perf_counter() - t) * 1000.0


def step(ready_s: float, deadline_s: float, period_s: float) -> tuple:
    """One frame's outcome.

    ``deadline_s`` is the deadline the frame is due at. Returns
    ``(missed, shown_at)``: the deadlines it passed while not ready and the
    deadline it is shown at (where the next frame starts).
    """
    if ready_s <= deadline_s:
        return 0, deadline_s
    missed = math.ceil((ready_s - deadline_s) / period_s - 1e-9)
    return missed, deadline_s + missed * period_s


def run(args) -> int:
    hz = float(args.hz)
    if not 1.0 <= hz <= 1000.0:
        raise InputError("--hz must be between 1 and 1000")
    if not 0.0 < args.work_fraction < 1.0:
        raise InputError("--work-fraction must be between 0 and 1")
    period = 1.0 / hz
    gc.disable()
    if args.work_iters:
        iters = args.work_iters
        t = time.perf_counter()
        burn(iters)
        cal_ms = (time.perf_counter() - t) * 1000.0
    else:
        iters, cal_ms = calibrate(period * 1000.0 * args.work_fraction)
    out = sys.stdout if args.out == "-" else open(args.out, "a", encoding="utf-8", buffering=1)
    stop = {"now": False}

    def on_term(_sig, _frame):
        stop["now"] = True

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    header = {
        "schema": SCHEMA,
        "kind": "header",
        "id": args.id,
        "hz": hz,
        "period_ms": round(period * 1000.0, 4),
        "work_fraction": args.work_fraction,
        "work_iters": iters,
        "work_cal_ms": round(cal_ms, 4),
        "t_unix_ms": int(time.time() * 1000),
    }
    out.write(json.dumps(header, sort_keys=True) + "\n")
    out.flush()

    clock = time.monotonic
    t0 = clock() + period
    end = None if args.duration <= 0 else t0 + args.duration
    deadline = t0  # the deadline this frame starts at
    last_ready = None
    win_end = t0 + 1.0
    frames, deadlines, missed, late_max, seq = [], 0, 0, 0.0, 0

    def flush(now_wall_ms):
        nonlocal frames, deadlines, missed, late_max, seq
        seq += 1
        line = {
            "schema": SCHEMA,
            "kind": "window",
            "seq": seq,
            "t_unix_ms": now_wall_ms,
            "frames_ms": frames,
            "deadlines": deadlines,
            "missed": missed,
            "wake_late_max_ms": round(late_max, 3),
        }
        out.write(json.dumps(line, sort_keys=True) + "\n")
        out.flush()
        frames, deadlines, missed, late_max = [], 0, 0, 0.0

    while not stop["now"]:
        now = clock()
        if deadline > now:
            time.sleep(deadline - now)
        woke = clock()
        late_max = max(late_max, (woke - deadline) * 1000.0)
        burn(iters)
        ready = clock()
        due = deadline + period
        m, shown = step(ready, due, period)
        if last_ready is not None:
            frames.append(round((ready - last_ready) * 1000.0, 3))
        last_ready = ready
        deadlines += 1 + m
        missed += m
        deadline = shown
        if ready >= win_end:
            flush(int(time.time() * 1000))
            while win_end <= ready:
                win_end += 1.0
        if end is not None and ready >= end:
            break
    if deadlines:
        flush(int(time.time() * 1000))
    if out is not sys.stdout:
        out.close()
    return 0


# ---------------------------------------------------------------- reading


def read(path: str) -> tuple:
    """(header, windows) of a frametime file; InputError on a bad line."""
    header, windows = None, []
    try:
        f = sys.stdin if path == "-" else open(path, encoding="utf-8")
    except OSError as e:
        raise InputError(f"{path}: unreadable: {e}") from None
    with f:
        for n, raw in enumerate(f, 1):
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
            except ValueError:
                raise InputError(f"{path}:{n}: not JSON") from None
            if not isinstance(rec, dict) or rec.get("schema") != SCHEMA:
                raise InputError(f"{path}:{n}: schema {rec.get('schema') if isinstance(rec, dict) else None!r}, expected {SCHEMA}")
            fields = HEADER_FIELDS if rec.get("kind") == "header" else WINDOW_FIELDS
            missing = [k for k in fields if k not in rec]
            if missing:
                raise InputError(f"{path}:{n}: missing {missing}")
            if rec["kind"] == "header":
                if header is not None:
                    raise InputError(f"{path}:{n}: a second header")
                header = rec
            elif rec["kind"] == "window":
                if header is None:
                    raise InputError(f"{path}:{n}: a window before the header")
                if rec["missed"] > rec["deadlines"] or rec["missed"] < 0:
                    raise InputError(f"{path}:{n}: missed {rec['missed']} of {rec['deadlines']} deadlines")
                windows.append(rec)
            else:
                raise InputError(f"{path}:{n}: kind {rec['kind']!r}")
    if header is None:
        raise InputError(f"{path}: no header")
    return header, windows


def pct(values: list, q: float):
    """Nearest-rank percentile (the same rule as report.py and verdict.py)."""
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


def fold(windows: list) -> dict:
    frames = [ms for w in windows for ms in w["frames_ms"]]
    deadlines = sum(w["deadlines"] for w in windows)
    missed = sum(w["missed"] for w in windows)
    return {
        "windows": len(windows),
        "frames": len(frames),
        "p50_ms": pct(frames, 0.50),
        "p95_ms": pct(frames, 0.95),
        "p99_ms": pct(frames, 0.99),
        "max_ms": max(frames) if frames else None,
        "deadlines": deadlines,
        "missed": missed,
        "missed_fraction": (missed / deadlines) if deadlines else None,
    }


def read_phases(path: str) -> list:
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for n, raw in enumerate(f, 1):
                if not raw.strip():
                    continue
                try:
                    rec = json.loads(raw)
                    out.append((str(rec["phase"]), int(rec["start_unix_ms"]), int(rec["end_unix_ms"])))
                except (ValueError, KeyError, TypeError):
                    raise InputError(f"{path}:{n}: not a phase record") from None
    except OSError as e:
        raise InputError(f"{path}: unreadable: {e}") from None
    return out


def summarize(path: str, phases_path=None) -> dict:
    """The per-phase (or whole-file) fold. A window belongs to the phase its
    end falls in, minus its first second (the window then started inside)."""
    header, windows = read(path)
    out = {"schema": "blut.frametime-summary/v1", "hz": header["hz"], "work_fraction": header["work_fraction"],
           "work_iters": header["work_iters"], "phases": {}}
    if phases_path is None:
        out["phases"]["all"] = fold(windows)
        return out
    for name, start, end in read_phases(phases_path):
        inside = [w for w in windows if start + 1000 <= w["t_unix_ms"] <= end]
        out["phases"][name] = fold(inside)
    return out


# ---------------------------------------------------------------- main


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("run", help="run the frame loop")
    q.add_argument("--hz", type=float, default=144.0, help="display refresh rate (default 144)")
    q.add_argument("--work-fraction", type=float, default=0.5, help="CPU work per frame, as a share of the frame budget")
    q.add_argument("--work-iters", type=int, default=0, help="pin the workload instead of calibrating it")
    q.add_argument("--duration", type=float, default=0.0, help="seconds; 0 runs until SIGTERM")
    q.add_argument("--id", default="frametime")
    q.add_argument("--out", default="-")
    q = sub.add_parser("summarize", help="frame-time percentiles and missed fraction")
    q.add_argument("file")
    q.add_argument("--phases", default=None, help="a run's phases.jsonl: fold per phase")
    q = sub.add_parser("check", help="validate a file")
    q.add_argument("file")
    args = p.parse_args(argv)
    try:
        if args.cmd == "run":
            return run(args)
        if args.cmd == "summarize":
            print(json.dumps(summarize(args.file, args.phases), indent=2, sort_keys=True))
            return 0
        _, windows = read(args.file)
        if not windows:
            raise InputError(f"{args.file}: no window lines")
        return 0
    except InputError as e:
        print(f"frametime.py: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
