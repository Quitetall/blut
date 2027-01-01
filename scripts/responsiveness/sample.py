#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sample host pressure, CPU, memory, IO and queue state once a second.

One JSON line per second (schema ``blut.resp-sample/v1``) to ``--out``:

- PSI ``some``/``full`` ``avg10`` and ``total`` for cpu, memory and io,
  system-wide (``/proc/pressure``) and for session.slice, app.slice (flagged
  ``contaminated``: it holds batch work beside the desktop), the probe unit,
  ci.slice, every ``[queue.slices]`` target of broker.toml and the harness's
  own drivers slice;
- each of those cgroups' ``cpu.stat`` usage, ``memory.events``, selected
  ``memory.stat`` counters and ``io.stat``, and the tightest ``cpu.max``,
  ``memory.high`` and ``memory.max`` on its path (``limits``: the
  participation cap in force, wherever it was set);
- ``/proc/stat`` busy and total jiffies (iowait counts as idle),
  ``/proc/loadavg``, ``/proc/vmstat`` swap, fault and refault counters,
  ``MemAvailable`` and ``SwapFree``, and each disk's ``io_ticks``;
- the presence state and frozen count from the admission state directory's
  ``presence.json`` and ``presence_override.json`` (files only: no probe), and
  the number of frozen cgroups under the watched slices;
- every ``--queue-every`` seconds, ``blut queue status --json`` and ``blut
  queue pools --json``, folded to counts.

Stdlib only; it reads files and runs ``blut`` and ``loginctl`` read-only. It
is part of the responsiveness harness (docs/HOST_SCHEDULING.md, S6-harness),
outside the engine, so the engine itself gains no monitoring.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time

SCHEMA = "blut.resp-sample/v1"
RESOURCES = ("cpu", "memory", "io")
VMSTAT_KEYS = (
    "pswpin",
    "pswpout",
    "pgmajfault",
    "workingset_refault_anon",
    "workingset_refault_file",
    "allocstall_normal",
    "allocstall_movable",
    "oom_kill",
)
MEMSTAT_KEYS = ("workingset_refault_anon", "workingset_refault_file", "pgmajfault")
MEMEVENT_KEYS = ("high", "max", "oom", "oom_kill")
HOLD_ONLY_DEFAULT = ("capacity.", "queue.order")


class InputError(Exception):
    """A file that should parse does not."""


# ---------------------------------------------------------------- parsers


def parse_pressure(text: str) -> dict:
    """Parse a PSI file (``/proc/pressure/*`` or a cgroup ``*.pressure``).

    Returns ``{"some": {"avg10", "avg60", "avg300", "total"}, "full": ...}``
    with only the lines the file has: the system ``irq`` file and a 5.10
    kernel's ``cpu`` file have one line. ``total`` is cumulative stall time in
    microseconds. A line that does not parse raises ``InputError``.
    """
    out: dict = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        kind, _, rest = line.partition(" ")
        if kind not in ("some", "full"):
            raise InputError(f"pressure line names neither some nor full: {raw!r}")
        fields = {}
        for part in rest.split():
            key, sep, value = part.partition("=")
            if not sep:
                raise InputError(f"pressure field without '=': {part!r}")
            try:
                fields[key] = int(value) if key == "total" else float(value)
            except ValueError:
                raise InputError(f"pressure field {key} is not a number: {value!r}") from None
        missing = {"avg10", "avg60", "avg300", "total"} - fields.keys()
        if missing:
            raise InputError(f"pressure line lacks {sorted(missing)}: {raw!r}")
        out[kind] = fields
    if not out:
        raise InputError("empty pressure file")
    return out


def parse_flat_keyed(text: str) -> dict:
    """``key value`` lines (cpu.stat, memory.events, memory.stat, vmstat)."""
    out = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        try:
            out[parts[0]] = int(parts[1])
        except ValueError:
            continue
    return out


def parse_io_stat(text: str) -> dict:
    """``MAJ:MIN rbytes=.. wbytes=..`` lines to ``{dev: {key: int}}``."""
    out = {}
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        dev, fields = parts[0], {}
        for part in parts[1:]:
            key, _, value = part.partition("=")
            try:
                fields[key] = int(value)
            except ValueError:
                continue
        out[dev] = fields
    return out


def parse_proc_stat(text: str) -> dict:
    """The aggregate ``cpu`` line of /proc/stat as busy and total jiffies.

    Busy is user + nice + system + irq + softirq + steal; idle and iowait
    count as idle (a CPU waiting on IO is free for other work). guest and
    guest_nice are already inside user and nice, so they are left out.
    """
    for line in text.splitlines():
        if line.startswith("cpu "):
            v = [int(x) for x in line.split()[1:]]
            v += [0] * (8 - len(v))
            user, nice, system, idle, iowait, irq, softirq, steal = v[:8]
            busy = user + nice + system + irq + softirq + steal
            return {"busy": busy, "total": busy + idle + iowait}
    raise InputError("no aggregate cpu line in /proc/stat")


def parse_meminfo(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        if key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
            out[key + "_kb"] = int(rest.split()[0])
    return out


def parse_disk_stat(text: str) -> dict:
    """``/sys/block/<dev>/stat``: io_ticks (ms the device was busy), in flight."""
    v = text.split()
    if len(v) < 10:
        raise InputError("short disk stat line")
    return {"io_ticks_ms": int(v[9]), "in_flight": int(v[8])}


def parse_cpu_max(text: str):
    """``cpu.max`` (``"QUOTA PERIOD"`` or ``"max PERIOD"``) as cores, or None."""
    parts = text.split()
    if len(parts) != 2:
        raise InputError(f"cpu.max is not 'QUOTA PERIOD': {text!r}")
    if parts[0] == "max":
        return None
    try:
        return int(parts[0]) / int(parts[1])
    except (ValueError, ZeroDivisionError):
        raise InputError(f"cpu.max is not 'QUOTA PERIOD': {text!r}") from None


def parse_memory_limit(text: str):
    """``memory.high`` or ``memory.max`` in bytes, or None for ``max``."""
    value = text.strip()
    if value == "max":
        return None
    try:
        return int(value)
    except ValueError:
        raise InputError(f"not a memory limit: {text!r}") from None


def parse_cpu_list(text: str) -> int:
    """How many CPUs a kernel CPU list (``"0-3,8,10-11"``) names."""
    n = 0
    for part in text.strip().split(","):
        if not part:
            continue
        lo, sep, hi = part.partition("-")
        try:
            a, b = int(lo), int(hi) if sep else int(lo)
        except ValueError:
            raise InputError(f"not a CPU list: {text!r}") from None
        if b < a:
            raise InputError(f"not a CPU list: {text!r}")
        n += b - a + 1
    return n


def effective_limits(root: str, rel: str) -> dict:
    """The tightest CPU and memory limits on ``rel`` and its ancestors up to
    ``root`` (the user manager): the caps the kernel enforces on everything
    in it, wherever on the path a participation profile set them.

    ``cpu_max_cores`` from ``cpu.max``; ``memory_high_bytes`` and
    ``memory_max_bytes``; None when nothing on the path limits it. A file
    that does not parse is skipped: the sampler never fails on one cgroup.
    ``cpus_allowed`` is how many CPUs ``rel``'s ``cpuset.cpus.effective``
    names (a PT-PIN ``AllowedCPUs=`` on it or an ancestor), when fewer than
    the user manager's own; None when nothing pins it, or the cpuset
    controller is not there to read.
    """
    out = {"cpu_max_cores": None, "memory_high_bytes": None, "memory_max_bytes": None, "cpus_allowed": None}
    counts = []
    for base in (os.path.join(root, *[p for p in rel.split("/") if p]), root):
        text = read_text(os.path.join(base, "cpuset.cpus.effective"))
        try:
            counts.append(parse_cpu_list(text) if text is not None else None)
        except InputError:
            counts.append(None)
    own, manager = counts
    if own is not None and manager is not None and own < manager:
        out["cpus_allowed"] = own
    parts = [p for p in rel.split("/") if p]
    for depth in range(len(parts), -1, -1):
        base = os.path.join(root, *parts[:depth])
        for key, name, parse in (
            ("cpu_max_cores", "cpu.max", parse_cpu_max),
            ("memory_high_bytes", "memory.high", parse_memory_limit),
            ("memory_max_bytes", "memory.max", parse_memory_limit),
        ):
            text = read_text(os.path.join(base, name))
            if text is None:
                continue
            try:
                value = parse(text)
            except InputError:
                continue
            if value is not None and (out[key] is None or value < out[key]):
                out[key] = value
    return out


def unit_oom_kills(base: str) -> dict:
    """``oom_kill`` of each child cgroup (unit) of the slice at ``base``.

    bakeoff.py metrics places a slice's OOM kills in the planted hog's unit
    only when every other unit's kills are read here (docs/BAKEOFF.md,
    ``oom_outside_jobs``). A child whose count cannot be read is ``None``,
    which keeps that slice's kills unplaced.
    """
    out = {}
    try:
        children = sorted(os.listdir(base))
    except OSError:
        return out
    for child in children:
        path = os.path.join(base, child)
        if not os.path.isdir(path):
            continue
        events = parse_flat_keyed(read_text(os.path.join(path, "memory.events")) or "")
        out[child] = events.get("oom_kill")
    return out


def slice_path(unit: str) -> str:
    """The cgroup path of a slice, relative to its manager's root.

    systemd nests ``a-b.slice`` under ``a.slice``: ``blut-resp-x.slice`` lives
    at ``blut.slice/blut-resp.slice/blut-resp-x.slice``.
    """
    if not unit.endswith(".slice"):
        raise ValueError(f"not a slice: {unit}")
    stem = unit[: -len(".slice")]
    if stem in ("", "-"):
        return ""
    parts = stem.split("-")
    return "/".join("-".join(parts[: i + 1]) + ".slice" for i in range(len(parts)))


def hold_only_waiting(snapshot: dict, prefixes=HOLD_ONLY_DEFAULT) -> int:
    """Nodes held only by capacity or queue order: work the host could run.

    A node counts when it is ``held`` and every hold's rule starts with one of
    ``prefixes`` (``capacity.`` or ``queue.order`` by default), so a rule, a
    pause, a pool, presence or ``--after`` hold keeps it out.
    """
    n = 0
    for job in snapshot.get("jobs") or []:
        for node in job.get("nodes") or []:
            if node.get("state") != "held":
                continue
            holds = node.get("held_by") or []
            if holds and all(str(h.get("rule", "")).startswith(prefixes) for h in holds):
                n += 1
    return n


def fold_queue(status: dict, pools) -> dict:
    """Counts from a ``blut.queue/v1`` snapshot and ``queue pools --json``."""
    by_state: dict = {}
    by_class: dict = {}
    by_rule: dict = {}
    jobs = status.get("jobs") or []
    for job in jobs:
        cls = str(job.get("class", "?"))
        for node in job.get("nodes") or []:
            state = str(node.get("state", "?"))
            by_state[state] = by_state.get(state, 0) + 1
            if state in ("held", "queued", "running", "paused"):
                key = f"{cls}.{state}"
                by_class[key] = by_class.get(key, 0) + 1
            for hold in node.get("held_by") or []:
                rule = str(hold.get("rule", "?"))
                by_rule[rule] = by_rule.get(rule, 0) + 1
    out = {
        "schema": status.get("schema"),
        "jobs": len(jobs),
        "nodes_by_state": by_state,
        "nodes_by_class_state": by_class,
        "holds_by_rule": by_rule,
        "held_capacity_only": hold_only_waiting(status),
        "presence": status.get("presence"),
    }
    if isinstance(pools, dict):
        pools = pools.get("pools", [])
    if isinstance(pools, list):
        out["pools"] = {
            str(p.get("name")): {"used": p.get("used"), "capacity": p.get("capacity")}
            for p in pools
            if isinstance(p, dict)
        }
    return out


# ---------------------------------------------------------------- sampler


def read_text(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return None


def user_manager_cgroup(proc_root: str, uid: int) -> str:
    """This user's manager cgroup, relative to the cgroup root.

    Taken from ``/proc/self/cgroup`` when this process runs under the manager
    (cut at ``user@<uid>.service``), else the conventional path.
    """
    text = read_text(os.path.join(proc_root, "self", "cgroup")) or ""
    marker = f"user@{uid}.service"
    for line in text.splitlines():
        path = line.split(":", 2)[-1]
        if marker in path:
            return path[: path.index(marker) + len(marker)].lstrip("/")
    return f"user.slice/user-{uid}.slice/user@{uid}.service"


class Sampler:
    def __init__(self, args):
        self.args = args
        self.proc = args.proc_root
        self.cgroot = args.cgroup_root
        self.sys = args.sys_root
        uid = os.getuid() if hasattr(os, "getuid") else 0
        self.user_cg = args.user_cgroup or user_manager_cgroup(self.proc, uid)
        self.watch = self._watch_list()
        self.disks = [d for d in args.disks.split(",") if d] if args.disks else self._find_disks()
        self.admission = args.admission_dir or default_admission_dir()
        self.last_queue = 0.0
        self.last_lock = 0.0
        self.locked = None
        self.exec_seen: set = set()
        self.exec_count = 0

    def _watch_list(self):
        """(name, cgroup path relative to the user manager, flags)."""
        names = [("session.slice", slice_path("session.slice"), {})]
        names.append(("app.slice", slice_path("app.slice"), {"contaminated": True}))
        if self.args.probe_unit:
            names.append(("probe", f"{slice_path('app.slice')}/{self.args.probe_unit}", {}))
        names.append(("ci.slice", slice_path("ci.slice"), {}))
        for target in queue_slices(self.args.broker_config):
            if target not in (n for n, _, _ in names):
                names.append((target, slice_path(target), {}))
        if self.args.drivers_slice:
            names.append(("drivers", slice_path(self.args.drivers_slice), {"unit": self.args.drivers_slice}))
        return names

    def _find_disks(self):
        try:
            return sorted(d for d in os.listdir(os.path.join(self.sys, "block")) if d.startswith("nvme"))
        except OSError:
            return []

    def cgroup(self, rel: str, flags: dict) -> dict:
        base = os.path.join(self.cgroot, self.user_cg, rel)
        if not os.path.isdir(base):
            return {"absent": True, **flags}
        out: dict = dict(flags)
        psi = {}
        for res in RESOURCES:
            text = read_text(os.path.join(base, f"{res}.pressure"))
            if text is None:
                continue
            try:
                psi[res] = parse_pressure(text)
            except InputError as e:
                psi[res] = {"error": str(e)}
        out["psi"] = psi
        cpu = parse_flat_keyed(read_text(os.path.join(base, "cpu.stat")) or "")
        if "usage_usec" in cpu:
            out["cpu_usage_usec"] = cpu["usage_usec"]
        events = parse_flat_keyed(read_text(os.path.join(base, "memory.events")) or "")
        if events:
            out["memory_events"] = {k: events.get(k, 0) for k in MEMEVENT_KEYS}
            out["unit_oom_kills"] = unit_oom_kills(base)
        mstat = parse_flat_keyed(read_text(os.path.join(base, "memory.stat")) or "")
        if mstat:
            out["memory_stat"] = {k: mstat[k] for k in MEMSTAT_KEYS if k in mstat}
        io = read_text(os.path.join(base, "io.stat"))
        if io is not None:
            out["io_stat"] = parse_io_stat(io)
        out["limits"] = effective_limits(os.path.join(self.cgroot, self.user_cg), rel)
        return out

    def frozen_cgroups(self) -> int:
        """Child cgroups of the watched slices whose cgroup.events says frozen."""
        n = 0
        for _, rel, _ in self.watch:
            base = os.path.join(self.cgroot, self.user_cg, rel)
            try:
                children = os.listdir(base)
            except OSError:
                continue
            for child in children:
                events = read_text(os.path.join(base, child, "cgroup.events"))
                if events and parse_flat_keyed(events).get("frozen") == 1:
                    n += 1
        return n

    def presence(self) -> dict:
        out: dict = {}
        record = read_json(os.path.join(self.admission, "presence.json"))
        if isinstance(record, dict):
            out.update(
                state=record.get("state"),
                source=record.get("source"),
                why=record.get("why"),
                frozen=record.get("frozen"),
                tick_unix_ms=record.get("tick_unix_ms"),
            )
        override = read_json(os.path.join(self.admission, "presence_override.json"))
        if isinstance(override, dict):
            out["override"] = {"state": override.get("state"), "until_unix_ms": override.get("until_unix_ms")}
        return out

    def queue(self) -> dict:
        blut = self.args.blut
        out: dict = {}
        status = run_json([blut, "queue", "status", "--json"], self.args.queue_timeout)
        pools = run_json([blut, "queue", "pools", "--json"], self.args.queue_timeout)
        if isinstance(status, dict) and "error" not in status:
            out = fold_queue(status, pools if not (isinstance(pools, dict) and "error" in pools) else None)
        else:
            out = {"error": (status or {}).get("error", "no output")}
        return out

    def locked_hint(self):
        if not self.args.loginctl:
            return None
        uid = str(os.getuid())
        display = run_text([self.args.loginctl, "show-user", uid, "-p", "Display", "--value"], 5)
        if not display:
            return None
        value = run_text([self.args.loginctl, "show-session", display, "-p", "LockedHint", "--value"], 5)
        return {"yes": True, "no": False}.get(value)

    def count_exec(self):
        """Distinct live processes named ``--count-exec`` seen so far (a lower bound)."""
        name = self.args.count_exec
        try:
            pids = [p for p in os.listdir(self.proc) if p.isdigit()]
        except OSError:
            return self.exec_count
        for pid in pids:
            comm = read_text(os.path.join(self.proc, pid, "comm"))
            if comm and comm.strip() == name and pid not in self.exec_seen:
                self.exec_seen.add(pid)
                self.exec_count += 1
        return self.exec_count

    def readings_refreshes(self) -> dict:
        """``at_ms`` of each GPU reading in the shared readings cache."""
        data = read_json(os.path.join(self.admission, "readings.json"))
        if not isinstance(data, dict):
            return {}
        readings = data.get("readings")
        if not isinstance(readings, dict):
            return {}
        return {k: v.get("at_ms") for k, v in readings.items() if k.startswith("gpu") and isinstance(v, dict)}

    def sample(self, seq: int) -> dict:
        now = time.time()
        line: dict = {"schema": SCHEMA, "seq": seq, "t_unix_ms": int(now * 1000)}
        system = {}
        for res in RESOURCES + ("irq",):
            text = read_text(os.path.join(self.proc, "pressure", res))
            if text is not None:
                try:
                    system[res] = parse_pressure(text)
                except InputError as e:
                    system[res] = {"error": str(e)}
        cgroups = {"system": {"psi": system}}
        for name, rel, flags in self.watch:
            cgroups[name] = self.cgroup(rel, flags)
        line["cgroups"] = cgroups
        stat = read_text(os.path.join(self.proc, "stat"))
        line["stat"] = parse_proc_stat(stat) if stat else None
        load = read_text(os.path.join(self.proc, "loadavg"))
        line["loadavg"] = [float(x) for x in load.split()[:3]] if load else None
        vm = parse_flat_keyed(read_text(os.path.join(self.proc, "vmstat")) or "")
        line["vmstat"] = {k: vm.get(k) for k in VMSTAT_KEYS}
        line["meminfo"] = parse_meminfo(read_text(os.path.join(self.proc, "meminfo")) or "")
        disks = {}
        for dev in self.disks:
            text = read_text(os.path.join(self.sys, "block", dev, "stat"))
            if text:
                try:
                    disks[dev] = parse_disk_stat(text)
                except InputError:
                    pass
        line["disks"] = disks
        line["presence"] = self.presence()
        line["frozen_cgroups"] = self.frozen_cgroups()
        line["readings_at_ms"] = self.readings_refreshes()
        if self.args.count_exec:
            line["exec_count"] = {self.args.count_exec: self.count_exec()}
        mono = time.monotonic()
        if self.args.loginctl and mono - self.last_lock >= self.args.lock_every:
            self.locked = self.locked_hint()
            self.last_lock = mono
        line["locked_hint"] = self.locked
        if self.args.queue_every > 0 and mono - self.last_queue >= self.args.queue_every:
            self.last_queue = mono
            line["queue"] = self.queue()
        return line


def read_json(path: str):
    text = read_text(path)
    if text is None:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def run_text(argv, timeout):
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def run_json(argv, timeout):
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)
    except FileNotFoundError:
        return {"error": f"{argv[0]}: not found"}
    except subprocess.TimeoutExpired:
        return {"error": f"{' '.join(argv)}: timed out after {timeout}s"}
    except OSError as e:
        return {"error": f"{argv[0]}: {e}"}
    if done.returncode != 0:
        return {"error": f"{' '.join(argv)}: exit {done.returncode}: {done.stderr.strip()[:200]}"}
    try:
        return json.loads(done.stdout)
    except ValueError:
        return {"error": f"{' '.join(argv)}: output is not JSON"}


def default_admission_dir() -> str:
    explicit = os.environ.get("BLUT_ADMISSION_DIR")
    if explicit:
        return explicit
    state = os.environ.get("XDG_STATE_HOME")
    if state and os.path.isabs(state):
        return os.path.join(state, "blut", "admission")
    return os.path.join(os.path.expanduser("~"), ".local", "state", "blut", "admission")


def default_broker_config() -> str:
    explicit = os.environ.get("BLUT_BROKER_CONFIG")
    if explicit:
        return explicit
    config = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(config, "blut", "broker.toml")


def queue_slices(path) -> list:
    """The slice units ``[queue.slices]`` maps classes to (none when absent)."""
    if not path:
        return []
    try:
        import tomllib
    except ImportError:  # Python < 3.11
        return []
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except (OSError, ValueError):
        return []
    slices = (data.get("queue") or {}).get("slices") or {}
    return sorted({v for v in slices.values() if isinstance(v, str) and v.endswith(".slice")})


# ---------------------------------------------------------------- preflight


def cpu_usage(base: str) -> dict:
    """usage_usec of ``base`` and of each child cgroup, by name ("" is base)."""
    out = {}
    own = parse_flat_keyed(read_text(os.path.join(base, "cpu.stat")) or "").get("usage_usec")
    if own is not None:
        out[""] = own
    try:
        children = sorted(os.listdir(base))
    except OSError:
        children = []
    for child in children:
        if os.path.isdir(os.path.join(base, child)):
            v = parse_flat_keyed(read_text(os.path.join(base, child, "cpu.stat")) or "").get("usage_usec")
            if v is not None:
                out[child] = v
    return out


def is_desktop_unit(name: str) -> bool:
    """A unit the desktop started: XDG app units (``app-*``) and D-Bus activations (``dbus-*``)."""
    return name.startswith(("app-", "dbus-"))


def preflight(args) -> int:
    """Refuse (exit 3) unless the host is quiet enough to measure; print the facts as JSON.

    Refused when load1 is above ``--max-load``, ci.slice used more than
    ``--ci-busy-core`` of one core over the window (a CI unit is busy),
    non-desktop units in app.slice used more than ``--app-cpu-share`` of the
    machine, or SwapFree is below ``--min-swap-free`` of SwapTotal. Read-only.
    """
    proc, uid = args.proc_root, os.getuid()
    user = os.path.join(args.cgroup_root, args.user_cgroup or user_manager_cgroup(proc, uid))
    facts: dict = {"schema": "blut.resp-preflight/v1", "refusals": []}
    refuse = facts["refusals"].append
    stat_text = read_text(os.path.join(proc, "stat")) or ""
    ncpu = sum(1 for ln in stat_text.splitlines() if ln.startswith("cpu") and ln[3:4].isdigit()) or 1
    facts["cpus"] = ncpu
    load = read_text(os.path.join(proc, "loadavg"))
    if load is None:
        refuse("loadavg unreadable")
    else:
        facts["load1"] = float(load.split()[0])
        if facts["load1"] > args.max_load:
            refuse(f"load1 {facts['load1']} is above {args.max_load}")
    mem = parse_meminfo(read_text(os.path.join(proc, "meminfo")) or "")
    total, free = mem.get("SwapTotal_kb"), mem.get("SwapFree_kb")
    if total is None or free is None:
        refuse("meminfo has no swap lines")
    elif total > 0:
        facts["swap_free_fraction"] = round(free / total, 4)
        facts["swap_free_kb"] = free
        if free / total < args.min_swap_free:
            refuse(f"SwapFree {free} kB is {free / total:.1%} of swap, below {args.min_swap_free:.0%}")
    ci = os.path.join(user, slice_path("ci.slice"))
    app = os.path.join(user, slice_path("app.slice"))
    ci0, app0 = cpu_usage(ci), cpu_usage(app)
    t0 = time.monotonic()
    time.sleep(args.window)
    span_us = max((time.monotonic() - t0) * 1e6, 1.0)
    ci1, app1 = cpu_usage(ci), cpu_usage(app)
    if "" in ci0 and "" in ci1:
        cores = (ci1[""] - ci0[""]) / span_us
        facts["ci_cores"] = round(cores, 4)
        facts["ci_busy_units"] = sorted(
            k for k in ci1 if k and k in ci0 and (ci1[k] - ci0[k]) / span_us > args.ci_busy_core
        )
        if cores > args.ci_busy_core:
            refuse(f"ci.slice used {cores:.2f} core(s) over {args.window:g}s: a CI unit is busy")
    else:
        facts["ci_cores"] = None
    busy = {k: (app1[k] - app0[k]) / span_us for k in app1 if k and k in app0 and not is_desktop_unit(k)}
    share = sum(busy.values()) / ncpu
    facts["app_nondesktop_share"] = round(share, 4)
    facts["app_nondesktop_top"] = [
        [k, round(v, 3)] for k, v in sorted(busy.items(), key=lambda kv: -kv[1])[:5] if v > 0
    ]
    if share > args.app_cpu_share:
        refuse(
            f"non-desktop units in app.slice used {share:.1%} of the CPU, above {args.app_cpu_share:.0%} "
            f"(top: {', '.join(k for k, _ in facts['app_nondesktop_top'][:3])})"
        )
    print(json.dumps(facts, indent=2, sort_keys=True))
    for reason in facts["refusals"]:
        print(f"preflight: refused: {reason}", file=sys.stderr)
    return 3 if facts["refusals"] else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--preflight", action="store_true", help="check the host is quiet (exit 0) or refuse (exit 3)")
    p.add_argument("--window", type=float, default=5.0, help="preflight: seconds to measure CPU over")
    p.add_argument("--max-load", type=float, default=2.0)
    p.add_argument("--ci-busy-core", type=float, default=0.10)
    p.add_argument("--app-cpu-share", type=float, default=0.05)
    p.add_argument("--min-swap-free", type=float, default=0.25)
    p.add_argument("--out", default="-", help="JSONL file to append to, or - for stdout")
    p.add_argument("--duration", type=float, default=0, help="seconds to sample; 0 runs until SIGTERM")
    p.add_argument("--interval", type=float, default=1.0)
    p.add_argument("--probe-unit", help="the probe's unit in app.slice, e.g. app-blut-resp-probe-<id>.service")
    p.add_argument("--drivers-slice", help="the slice the harness runs blut drivers in (for O1)")
    p.add_argument("--broker-config", default=None, help="broker.toml for [queue.slices]")
    p.add_argument("--admission-dir", default=None)
    p.add_argument("--blut", default="blut")
    p.add_argument("--queue-every", type=float, default=10.0, help="seconds between queue reads; 0 never")
    p.add_argument("--queue-timeout", type=float, default=8.0)
    p.add_argument("--loginctl", default="loginctl", help="loginctl program; empty to skip LockedHint")
    p.add_argument("--lock-every", type=float, default=5.0)
    p.add_argument("--count-exec", default="", help="count distinct live processes with this comm (O1)")
    p.add_argument("--disks", default="", help="comma list of block devices; default every nvme*")
    p.add_argument("--proc-root", default="/proc")
    p.add_argument("--cgroup-root", default="/sys/fs/cgroup")
    p.add_argument("--sys-root", default="/sys")
    p.add_argument("--user-cgroup", default="", help="the user manager's cgroup relative to the root")
    args = p.parse_args(argv)
    if args.broker_config is None:
        args.broker_config = default_broker_config()
    if args.preflight:
        return preflight(args)

    stop = {"now": False}

    def on_term(_sig, _frame):
        stop["now"] = True

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    sampler = Sampler(args)
    out = sys.stdout if args.out == "-" else open(args.out, "a", encoding="utf-8")
    start = time.monotonic()
    seq = 0
    try:
        while not stop["now"]:
            line = sampler.sample(seq)
            out.write(json.dumps(line, separators=(",", ":"), sort_keys=True) + "\n")
            out.flush()
            seq += 1
            if args.duration and seq >= args.duration / args.interval:
                break
            next_at = start + seq * args.interval
            while not stop["now"]:
                left = next_at - time.monotonic()
                if left <= 0:
                    break
                time.sleep(min(left, 0.2))
    finally:
        if out is not sys.stdout:
            out.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
