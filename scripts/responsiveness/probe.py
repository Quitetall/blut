#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A stand-in for the owner's apps: four loops, one histogram line a second.

Run it as ``systemd-run --user --slice=app.slice --unit=app-blut-resp-probe-<id>``
(run.sh does), so its own cgroup gives a clean PSI signal, and because it sits
in app.slice its pressure and IO latency are app.slice's too. Each loop is a
child process with gc off, so one loop never waits on another's GIL:

- tick: wake at an absolute deadline every 4 ms (250 Hz) and do about 0.5 ms
  of fixed work; record the lateness (wake minus deadline) and when the work
  completed;
- burst: every 2 s, a fixed CPU burst calibrated to about 50 ms at start
  (``--burst-iters`` pins it); record its wall and CPU time;
- mem: hold a 1 GiB anonymous working set and write every page every 30 s;
  record the time and the major faults (``/proc/self/stat``);
- io: every 2 s, write 4 KiB, fdatasync, drop it from the page cache and read
  it back, under ``~/.cache/blut-resp`` (the system disk); record the latency.

The parent prints one JSON line per second (schema ``blut.resp-probe/v1``):
the second's tick histogram (log buckets: n, p50, p99, p99.9, max, the counts
over 7 ms and over 17 ms, and the buckets themselves, so a phase's percentiles
can be merged exactly) and the burst, mem and io events that completed since
the last line. Every field is present on every line.

``--check FILE`` validates such a file instead (the CI smoke): at least one
line per second of ``--duration`` and every schema field on every line.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import selectors
import signal
import subprocess
import sys
import time

SCHEMA = "blut.resp-probe/v1"
# Log buckets: bucket b >= 1 holds values in [2^((b-1)/8), 2^(b/8)) microseconds;
# bucket 0 holds anything under 1 us. A bucket is about 9% wide.
BUCKETS_PER_OCTAVE = 8
LINE_FIELDS = (
    "schema",
    "id",
    "seq",
    "t_unix_ms",
    "interval_ms",
    "tick",
    "burst",
    "mem",
    "io",
    "burst_iters",
    "burst_cal_ms",
    "mem_bytes",
)
TICK_FIELDS = ("n", "missed", "p50_us", "p99_us", "p999_us", "max_us", "over_7ms", "over_17ms", "done_max_us", "hist")


def bucket_of(us: float) -> int:
    if us < 1:
        return 0
    return 1 + int(math.floor(BUCKETS_PER_OCTAVE * math.log2(us)))


def bucket_upper_us(b: int) -> float:
    """The upper edge of bucket ``b``: percentiles round up to it."""
    if b <= 0:
        return 1.0
    return 2.0 ** (b / BUCKETS_PER_OCTAVE)


def hist_percentile(hist: dict, q: float, max_us=None) -> float:
    """The ``q`` quantile (0..1) of a bucket histogram, as a bucket's upper edge.

    Capped at the exact maximum when one is given, so a single sample reads as
    itself. An empty histogram is 0.
    """
    total = sum(hist.values())
    if total == 0:
        return 0.0
    rank = max(1, math.ceil(q * total))
    seen = 0
    for b in sorted(hist, key=int):
        seen += hist[b]
        if seen >= rank:
            edge = bucket_upper_us(int(b))
            return min(edge, max_us) if max_us is not None else edge
    return float(max_us or 0)


def summarize_ticks(late_us: list, done_us: list, missed: int) -> dict:
    hist: dict = {}
    for v in late_us:
        key = str(bucket_of(v))
        hist[key] = hist.get(key, 0) + 1
    mx = max(late_us) if late_us else 0.0
    return {
        "n": len(late_us),
        "missed": missed,
        "p50_us": round(hist_percentile(hist, 0.50, mx), 1),
        "p99_us": round(hist_percentile(hist, 0.99, mx), 1),
        "p999_us": round(hist_percentile(hist, 0.999, mx), 1),
        "max_us": round(mx, 1),
        "over_7ms": sum(1 for v in late_us if v > 7000),
        "over_17ms": sum(1 for v in late_us if v > 17000),
        "done_max_us": round(max(done_us), 1) if done_us else 0.0,
        "hist": hist,
    }


# ---------------------------------------------------------------- loops


def spin(iters: int) -> int:
    x = 1
    for _ in range(iters):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
    return x


def calibrate(target_ms: float) -> tuple:
    """Iterations of ``spin`` that take about ``target_ms`` here, and their time."""
    iters = 20000
    for _ in range(6):
        t = time.perf_counter()
        spin(iters)
        ms = (time.perf_counter() - t) * 1000
        if ms > target_ms / 4:
            break
        iters *= 4
    iters = max(1, int(iters * target_ms / max(ms, 1e-3)))
    best = math.inf
    for _ in range(3):
        t = time.perf_counter()
        spin(iters)
        best = min(best, (time.perf_counter() - t) * 1000)
    return iters, best


def emit(obj) -> None:
    sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def wait_t0() -> int:
    line = sys.stdin.readline()
    if not line:
        sys.exit(0)
    return int(line)


def loop_tick(args) -> None:
    work_iters, _ = calibrate(args.tick_work_ms)
    emit({"k": "ready", "loop": "tick"})
    t0 = wait_t0()
    period = int(1e9 / args.tick_hz)
    deadline = t0
    sec = 0
    late, done, missed = [], [], 0
    sec_end = t0 + 1_000_000_000
    while True:
        now = time.monotonic_ns()
        if deadline > now:
            time.sleep((deadline - now) / 1e9)
        woke = time.monotonic_ns()
        if woke >= sec_end:
            # The second ended while asleep: flush it before this tick, which
            # belongs to the next one.
            emit({"k": "tick", "sec": sec, **summarize_ticks(late, done, missed)})
            late, done, missed = [], [], 0
            sec += 1
            sec_end += 1_000_000_000
            # A wake many seconds late leaves the seconds in between empty.
            while woke >= sec_end:
                emit({"k": "tick", "sec": sec, **summarize_ticks([], [], 0)})
                sec += 1
                sec_end += 1_000_000_000
        spin(work_iters)
        end = time.monotonic_ns()
        late.append((woke - deadline) / 1000)
        done.append((end - deadline) / 1000)
        deadline += period
        if deadline < end:
            skipped = (end - deadline) // period + 1
            missed += skipped
            deadline += skipped * period


def loop_burst(args) -> None:
    if args.burst_iters:
        iters = args.burst_iters
        t = time.perf_counter()
        spin(iters)
        cal = (time.perf_counter() - t) * 1000
    else:
        iters, cal = calibrate(args.burst_ms)
    emit({"k": "ready", "loop": "burst", "burst_iters": iters, "burst_cal_ms": round(cal, 3)})
    t0 = wait_t0()
    n = 0
    while True:
        at = t0 + int(n * args.burst_every * 1e9)
        now = time.monotonic_ns()
        if at > now:
            time.sleep((at - now) / 1e9)
        w, c = time.perf_counter(), time.process_time()
        spin(iters)
        emit(
            {
                "k": "burst",
                "wall_ms": round((time.perf_counter() - w) * 1000, 3),
                "cpu_ms": round((time.process_time() - c) * 1000, 3),
            }
        )
        n += 1


def faults() -> tuple:
    """(minor, major) faults of this process, from /proc/self/stat."""
    try:
        with open("/proc/self/stat", encoding="ascii") as f:
            fields = f.read().rsplit(")", 1)[1].split()
        return int(fields[7]), int(fields[9])
    except (OSError, IndexError, ValueError):
        return 0, 0


def loop_mem(args) -> None:
    size = args.mem_mib * 1024 * 1024
    page = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
    pages = len(range(0, size, page))
    buf = bytearray(size)
    emit({"k": "ready", "loop": "mem", "mem_bytes": size})
    t0 = wait_t0()
    n = 0
    while True:
        at = t0 + int(n * args.mem_every * 1e9)
        now = time.monotonic_ns()
        if at > now:
            time.sleep((at - now) / 1e9)
        fill = bytes([(n % 255) + 1]) * pages
        mn0, mj0 = faults()
        t = time.perf_counter()
        buf[::page] = fill  # one write per page
        ms = (time.perf_counter() - t) * 1000
        mn1, mj1 = faults()
        emit({"k": "mem", "ms": round(ms, 3), "majflt": mj1 - mj0, "minflt": mn1 - mn0, "first": n == 0})
        n += 1


def loop_io(args) -> None:
    os.makedirs(args.io_dir, exist_ok=True)
    path = os.path.join(args.io_dir, f"probe-{os.getpid()}.dat")
    payload = os.urandom(4096)
    emit({"k": "ready", "loop": "io"})
    t0 = wait_t0()
    n = 0
    try:
        while True:
            at = t0 + int(n * args.io_every * 1e9)
            now = time.monotonic_ns()
            if at > now:
                time.sleep((at - now) / 1e9)
            t = time.perf_counter()
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.write(fd, payload)
                os.fdatasync(fd)
            finally:
                os.close(fd)
            w = time.perf_counter()
            fd = os.open(path, os.O_RDONLY)
            try:
                if hasattr(os, "posix_fadvise"):
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                r = time.perf_counter()
                os.read(fd, 4096)
            finally:
                os.close(fd)
            end = time.perf_counter()
            emit(
                {
                    "k": "io",
                    "ms": round((w - t + end - r) * 1000, 3),
                    "write_ms": round((w - t) * 1000, 3),
                    "read_ms": round((end - r) * 1000, 3),
                }
            )
            n += 1
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


LOOPS = {"tick": loop_tick, "burst": loop_burst, "mem": loop_mem, "io": loop_io}


# ---------------------------------------------------------------- parent


def child_argv(loop: str, args) -> list:
    argv = [sys.executable, os.path.abspath(__file__), "--loop", loop]
    for flag, value in (
        ("--tick-hz", args.tick_hz),
        ("--tick-work-ms", args.tick_work_ms),
        ("--burst-ms", args.burst_ms),
        ("--burst-every", args.burst_every),
        ("--burst-iters", args.burst_iters),
        ("--mem-mib", args.mem_mib),
        ("--mem-every", args.mem_every),
        ("--io-every", args.io_every),
        ("--io-dir", args.io_dir),
    ):
        argv += [flag, str(value)]
    return argv


class LineReader:
    """Whole lines from a child's unbuffered stdout, read with os.read.

    A buffered readline after select could leave a second line in the buffer
    where select no longer sees it; this never does.
    """

    def __init__(self, stream):
        self.fd = stream.fileno()
        self.buf = b""
        self.eof = False

    def feed(self) -> list:
        chunk = os.read(self.fd, 65536)
        if not chunk:
            self.eof = True
            return []
        self.buf += chunk
        *lines, self.buf = self.buf.split(b"\n")
        return [json.loads(line) for line in lines if line.strip()]


def run_parent(args) -> int:
    stop = {"now": False}

    def on_term(_sig, _frame):
        stop["now"] = True

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    out = sys.stdout if args.out == "-" else open(args.out, "a", encoding="utf-8")
    children = {}
    sel = selectors.DefaultSelector()

    def read_events():
        """(loop, event) pairs from every child with output, at most 0.5 s wait."""
        got = []
        for key, _ in sel.select(timeout=0.5):
            loop, reader = key.data
            events = reader.feed()
            if reader.eof:
                sel.unregister(key.fileobj)
                got.append((loop, None))
            got.extend((loop, ev) for ev in events)
        return got

    try:
        for loop in LOOPS:
            proc = subprocess.Popen(child_argv(loop, args), stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
            children[loop] = proc
            sel.register(proc.stdout, selectors.EVENT_READ, (loop, LineReader(proc.stdout)))
        ready: dict = {}
        deadline = time.monotonic() + args.ready_timeout
        while len(ready) < len(LOOPS):
            if time.monotonic() > deadline or stop["now"]:
                print(f"probe: loops not ready: {sorted(set(LOOPS) - set(ready))}", file=sys.stderr)
                return 2
            for loop, ev in read_events():
                if ev is None:
                    print(f"probe: the {loop} loop exited before it was ready", file=sys.stderr)
                    return 2
                ready[loop] = ev
        t0 = time.monotonic_ns() + 50_000_000
        t0_unix_ms = int(time.time() * 1000) + 50
        for proc in children.values():
            proc.stdin.write(f"{t0}\n".encode())
            proc.stdin.flush()
        static = {
            "burst_iters": ready["burst"]["burst_iters"],
            "burst_cal_ms": ready["burst"]["burst_cal_ms"],
            "mem_bytes": ready["mem"]["mem_bytes"],
        }
        events = {"burst": [], "mem": [], "io": []}
        seq = 0
        while not stop["now"]:
            for loop, ev in read_events():
                if ev is None:
                    print(f"probe: the {loop} loop exited", file=sys.stderr)
                    return 2
                kind = ev.pop("k")
                if kind != "tick":
                    events[kind].append(ev)
                    continue
                sec = ev.pop("sec")
                record = {
                    "schema": SCHEMA,
                    "id": args.id,
                    "seq": seq,
                    "t_unix_ms": t0_unix_ms + (sec + 1) * 1000,
                    "interval_ms": 1000,
                    "tick": ev,
                    "burst": events["burst"],
                    "mem": events["mem"],
                    "io": events["io"],
                    **static,
                }
                events = {"burst": [], "mem": [], "io": []}
                out.write(json.dumps(record, separators=(",", ":"), sort_keys=True) + "\n")
                out.flush()
                seq += 1
                if args.duration and seq >= args.duration:
                    return 0
        return 0
    finally:
        for proc in children.values():
            if proc.poll() is None:
                proc.terminate()
        for proc in children.values():
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            for stream in (proc.stdin, proc.stdout):
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass
        if out is not sys.stdout:
            out.close()


# ---------------------------------------------------------------- check


def check_lines(lines: list, duration: float) -> list:
    """Problems with a probe JSONL file, empty when it is well formed."""
    problems = []
    records = []
    for i, line in enumerate(lines, 1):
        try:
            records.append(json.loads(line))
        except ValueError:
            problems.append(f"line {i}: not JSON")
    if duration and len(records) < int(duration):
        problems.append(f"{len(records)} line(s) for {duration:g}s: fewer than one a second")
    for i, rec in enumerate(records, 1):
        if not isinstance(rec, dict):
            problems.append(f"line {i}: not an object")
            continue
        if rec.get("schema") != SCHEMA:
            problems.append(f"line {i}: schema {rec.get('schema')!r}, expected {SCHEMA}")
        missing = [f for f in LINE_FIELDS if f not in rec]
        if missing:
            problems.append(f"line {i}: missing {missing}")
        tick = rec.get("tick")
        if isinstance(tick, dict):
            tmiss = [f for f in TICK_FIELDS if f not in tick]
            if tmiss:
                problems.append(f"line {i}: tick missing {tmiss}")
        else:
            problems.append(f"line {i}: tick is not an object")
        for k in ("burst", "mem", "io"):
            if k in rec and not isinstance(rec[k], list):
                problems.append(f"line {i}: {k} is not a list")
    return problems


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--duration", type=float, default=0, help="seconds (lines) to print; 0 runs until SIGTERM")
    p.add_argument("--out", default="-", help="JSONL file to append to, or - for stdout")
    p.add_argument("--id", default="", help="the run id, copied into every line")
    p.add_argument("--tick-hz", type=float, default=250.0)
    p.add_argument("--tick-work-ms", type=float, default=0.5)
    p.add_argument("--burst-ms", type=float, default=50.0)
    p.add_argument("--burst-every", type=float, default=2.0)
    p.add_argument("--burst-iters", type=int, default=0, help="pin the burst size; 0 calibrates")
    p.add_argument("--mem-mib", type=int, default=1024)
    p.add_argument("--mem-every", type=float, default=30.0)
    p.add_argument("--io-every", type=float, default=2.0)
    p.add_argument(
        "--io-dir",
        default=os.path.join(
            os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "blut-resp"
        ),
    )
    p.add_argument("--ready-timeout", type=float, default=60.0)
    p.add_argument("--check", metavar="FILE", help="validate a probe JSONL file (- for stdin) and exit")
    p.add_argument("--loop", choices=sorted(LOOPS), help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.check:
        if args.check == "-":
            lines = sys.stdin.read().splitlines()
        else:
            with open(args.check, encoding="utf-8") as f:
                lines = f.read().splitlines()
        problems = check_lines([ln for ln in lines if ln.strip()], args.duration)
        for problem in problems:
            print(f"probe check: {problem}", file=sys.stderr)
        if not problems:
            print(f"probe check: {len(lines)} line(s), every field present")
        return 1 if problems else 0
    if args.loop:
        gc.disable()
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        try:
            LOOPS[args.loop](args)
        except (BrokenPipeError, KeyboardInterrupt):
            pass
        return 0
    return run_parent(args)


if __name__ == "__main__":
    sys.exit(main())
