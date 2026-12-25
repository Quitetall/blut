#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Turn a trace into replayable load, through blut or through today's wrappers.

``load.py emit`` writes, under ``--out``:

- ``jobs/blut-resp-<job>.toml`` (``--arm blut``): one ``blut run`` command DAG
  per job (docs/GENERAL_RUNNER.md, "Command DAG TOML"), each node a stress-ng
  run with the node's needs, duration and a timeout (blut's hard limit is
  30 s later), or
  ``jobs/blut-resp-<job>.sh`` (``--arm wrappers``): the same nodes, in the same
  dependency order, each started through the wrapper the job names (``heavy``,
  ``oneoff`` or ``priority-build`` as installed in ``~/.local/bin``) under
  ``timeout -k 30``, so one trace replays through either arm;
- ``launch.jsonl`` (``blut.resp-launch/v1``): per job its arrival offset,
  class, project and the argv that starts it.

With ``--wrapper-pools`` (arm blut only), each job's ``blut run`` also takes,
per node, the ``heavy-*`` pool slots the S5 shim would take for the job's
wrapper (``--pool``, ``WRAPPER_POOLS``), so its nodes run as many at once as
the wrappers' slots allow; broker.toml must define those pools.

The input is one of:

- a trace (``blut.resp-trace/v1``, one job per line, such as the committed
  synthetic trace-ci13.jsonl: compile, link, test and container-gate shapes for
  13 projects, plus a batch trial-like load);
- a duration history (``durations.jsonl``: DurationSample lines from the
  admission state directory), one job per ``job_id`` with its nodes in order;
- with ``--manifest``, a projects manifest (``blut.resp-projects/v1``, see
  projects.example.toml): real mode, one job per project running its CI
  command in its worktree.

Trial-like jobs follow the trial contract (docs/HOST_SCHEDULING.md): class
batch, never ``--freezable``, long CPU nodes with timeouts; their
``command_gpu`` stub node (``kind = "gpu_stub"``) is emitted only with
``--gpu-stub``, which says a GPU is free. Stress-ng scratch goes on the system
disk: a scratch directory under ``/mnt/4tb`` (or any ``--forbid`` root), after
resolving symlinks, is refused.

``load.py replay --dir DIR`` starts every ``launch.jsonl`` entry at its
arrival offset, waits for all of them, and writes ``results.jsonl``; SIGTERM
passes on to every job (a ``blut run`` driver cancels its job). ``--dry-run``
prints the commands instead.

Exit codes: 0 done; 1 a replayed job failed; 2 bad input or a refused path.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shlex
import signal
import subprocess
import sys
import time

try:
    import tomllib
except ImportError:  # pragma: no cover - Python < 3.11
    tomllib = None

TRACE_SCHEMA = "blut.resp-trace/v1"
LAUNCH_SCHEMA = "blut.resp-launch/v1"
RESULT_SCHEMA = "blut.resp-result/v1"
MANIFEST_SCHEMA = "blut.resp-projects/v1"
CLASSES = ("ci", "batch")
KINDS = ("compile", "link", "test", "gate", "trial", "gpu_stub", "sleep")
WRAPPERS = {
    "heavy": ([], "heavy"),
    "heavy:4tb": (["HEAVY_POOL=4tb"], "heavy"),
    "heavy:wd": (["HEAVY_POOL=wd"], "heavy"),
    "oneoff": ([], "oneoff"),
    "priority-build": ([], "priority-build"),
}
# The pool slots the S5 heavy shim (contrib/wrappers/heavy, docs/HOST_SCHEDULING.md
# "S5-shims") takes per call of each wrapper when broker.toml defines the heavy-*
# pools: one slot of heavy-<HEAVY_POOL>, plus one of heavy-4tb-default on the 4tb
# pool when HEAVY_SLOTS is unset (as in a trace). priority-build is
# HEAVY_POOL=wd, oneoff HEAVY_POOL=oneoff. ``emit --wrapper-pools`` gives a
# blut-arm job these as ``--pool`` flags, so each of its nodes holds a slot as
# the same node started through the wrapper does.
WRAPPER_POOLS = {
    "heavy": ("heavy-4tb", "heavy-4tb-default"),
    "heavy:4tb": ("heavy-4tb", "heavy-4tb-default"),
    "heavy:wd": ("heavy-wd",),
    "oneoff": ("heavy-oneoff",),
    "priority-build": ("heavy-wd",),
}
DEFAULT_FORBID = ("/mnt/4tb",)
ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
JOB_KEYS = {
    "schema",
    "job",
    "project",
    "class",
    "arrival_s",
    "priority",
    "wrapper",
    "trial",
    "freezable",
    "nodes",
}
NODE_KEYS = {"id", "kind", "cpu", "ram", "gpu", "duration_s", "timeout_s", "after", "io_bytes"}
MANIFEST_TOP = {"schema", "defaults", "project"}
MANIFEST_DEFAULTS = {"class", "needs", "timeout", "wrapper", "arrival_s", "priority", "env_pass"}
MANIFEST_PROJECT = MANIFEST_DEFAULTS | {"name", "worktree", "run", "sh"}


class LoadError(Exception):
    """Bad input or a refused path: exit 2."""


# ---------------------------------------------------------------- sizes


def parse_bytes(text) -> int:
    """``512M``, ``8G``, ``4096`` to bytes (binary units)."""
    if isinstance(text, int):
        return text
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([KMGT]?)i?B?\s*", str(text), re.IGNORECASE)
    if not m:
        raise LoadError(f"not a size: {text!r}")
    scale = {"": 1, "K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}[m.group(2).upper()]
    return int(float(m.group(1)) * scale)


def fmt_bytes(n: int) -> str:
    """The shortest exact binary-unit form blut's needs grammar reads."""
    for unit, scale in (("G", 1 << 30), ("M", 1 << 20), ("K", 1 << 10)):
        if n >= scale and n % scale == 0:
            return f"{n // scale}{unit}"
    return str(n)


def parse_duration(text) -> int:
    """``90s``, ``30m``, ``2h`` to seconds."""
    m = re.fullmatch(r"\s*(\d+)\s*([smh])\s*", str(text))
    if not m:
        raise LoadError(f"not a duration (units required: s, m or h): {text!r}")
    return int(m.group(1)) * {"s": 1, "m": 60, "h": 3600}[m.group(2)]


# ---------------------------------------------------------------- paths


def check_scratch(path: str, forbid) -> str:
    """The absolute scratch path, refused when it, or what it resolves to, is under a forbidden root."""
    absolute = os.path.abspath(os.path.expanduser(path))
    candidates = {absolute, os.path.realpath(absolute)}
    for root in forbid:
        roots = {os.path.abspath(root).rstrip("/") or "/", os.path.realpath(root).rstrip("/") or "/"}
        for cand in candidates:
            if any(cand == r or cand.startswith(r + "/") for r in roots):
                raise LoadError(
                    f"scratch {path} is under {root}: stress-ng scratch must be on the system disk (refused)"
                )
    return absolute


def default_scratch() -> str:
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(cache, "blut-resp", "scratch")


# ---------------------------------------------------------------- input


def read_lines(path: str) -> list:
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError as e:
        raise LoadError(f"{path}: unreadable: {e}") from None
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            out.append((i, json.loads(line)))
        except ValueError:
            raise LoadError(f"{path}:{i}: not JSON") from None
    if not out:
        raise LoadError(f"{path}: empty")
    return out


def validate_job(where: str, job: dict) -> dict:
    unknown = set(job) - JOB_KEYS
    if unknown:
        raise LoadError(f"{where}: unknown key(s) {sorted(unknown)}")
    for key in ("job", "project", "class", "nodes"):
        if key not in job:
            raise LoadError(f"{where}: missing '{key}'")
    if not ID_RE.match(str(job["job"])):
        raise LoadError(f"{where}: job id {job['job']!r} must match {ID_RE.pattern}")
    if job["class"] not in CLASSES:
        raise LoadError(f"{where}: class {job['class']!r} is not one of {CLASSES}")
    prio = job.get("priority", 0)
    if not isinstance(prio, int) or not -8 <= prio <= 8:
        raise LoadError(f"{where}: priority {prio!r} is not -8..=8")
    wrapper = job.get("wrapper", "heavy")
    if wrapper not in WRAPPERS:
        raise LoadError(f"{where}: wrapper {wrapper!r} is not one of {sorted(WRAPPERS)}")
    trial = bool(job.get("trial", False))
    freezable = bool(job.get("freezable", False))
    if trial and job["class"] != "batch":
        raise LoadError(f"{where}: a trial-like job is class batch (the trial contract)")
    if trial and freezable:
        raise LoadError(f"{where}: a trial-like job is never freezable (the trial contract)")
    if freezable and job["class"] != "batch":
        raise LoadError(f"{where}: only batch work may be freezable")
    ids = set()
    nodes = []
    for n, node in enumerate(job["nodes"], 1):
        nwhere = f"{where}: node {n}"
        unknown = set(node) - NODE_KEYS
        if unknown:
            raise LoadError(f"{nwhere}: unknown key(s) {sorted(unknown)}")
        for key in ("id", "kind", "duration_s"):
            if key not in node:
                raise LoadError(f"{nwhere}: missing '{key}'")
        if not ID_RE.match(str(node["id"])) or node["id"] in ids:
            raise LoadError(f"{nwhere}: bad or duplicate id {node['id']!r}")
        if node["kind"] not in KINDS:
            raise LoadError(f"{nwhere}: kind {node['kind']!r} is not one of {KINDS}")
        for dep in node.get("after", []):
            if dep not in ids:
                raise LoadError(f"{nwhere}: after {dep!r} names no earlier node")
        if node["kind"] == "gpu_stub" and freezable:
            raise LoadError(f"{nwhere}: a GPU node is never freezable")
        ids.add(node["id"])
        nodes.append(dict(node))
    return {
        "job": job["job"],
        "project": str(job["project"]),
        "class": job["class"],
        "arrival_s": float(job.get("arrival_s", 0)),
        "priority": prio,
        "wrapper": wrapper,
        "trial": trial,
        "freezable": freezable,
        "nodes": nodes,
    }


def load_trace(path: str) -> list:
    lines = read_lines(path)
    first = lines[0][1]
    if isinstance(first, dict) and first.get("schema") == TRACE_SCHEMA:
        jobs = []
        for i, rec in lines:
            if not isinstance(rec, dict) or rec.get("schema") != TRACE_SCHEMA:
                raise LoadError(f"{path}:{i}: unknown schema {rec.get('schema') if isinstance(rec, dict) else rec!r}")
            jobs.append(validate_job(f"{path}:{i}", rec))
        names = [j["job"] for j in jobs]
        if len(set(names)) != len(names):
            raise LoadError(f"{path}: a job id appears twice")
        return jobs
    if isinstance(first, dict) and "elapsed_ms" in first and "job_id" in first:
        return from_durations(path, lines)
    raise LoadError(f"{path}: neither a {TRACE_SCHEMA} trace nor a durations.jsonl history")


def project_of(repo) -> str:
    if not repo:
        return "unknown"
    tail = str(repo).rstrip("/").split("/")[-1]
    if tail.endswith(".git"):
        tail = tail[:-4]
    return re.sub(r"[^a-z0-9_-]", "-", tail.lower()) or "unknown"


def from_durations(path: str, lines: list) -> list:
    """DurationSample lines: one job per job_id, its nodes chained by node_idx."""
    by_job: dict = {}
    for i, rec in lines:
        try:
            job_id = str(rec["job_id"])
            sample = {
                "idx": int(rec["node_idx"]),
                "elapsed_s": int(rec["elapsed_ms"]) / 1000,
                "start_ms": int(rec["finished_unix_ms"]) - int(rec["elapsed_ms"]),
                "queued_ms": int(rec.get("queued_ms") or 0),
                "needs": rec.get("needs") or {},
                "class": rec.get("class") or "ci",
                "repo": rec.get("repo"),
            }
        except (KeyError, TypeError, ValueError):
            raise LoadError(f"{path}:{i}: not a DurationSample") from None
        by_job.setdefault(job_id, []).append(sample)
    starts = {j: min(s["start_ms"] - s["queued_ms"] for s in ss) for j, ss in by_job.items()}
    t0 = min(starts.values())
    jobs = []
    for n, job_id in enumerate(sorted(by_job, key=lambda j: (starts[j], j)), 1):
        samples = sorted(by_job[job_id], key=lambda s: s["idx"])
        cls = samples[0]["class"] if samples[0]["class"] in CLASSES else "ci"
        nodes = []
        for s in samples:
            needs = s["needs"]
            gpu = int((needs.get("gpu") or {}).get("count") or 0)
            node = {
                "id": f"n{s['idx']}",
                "kind": "gpu_stub" if gpu else "compile",
                "cpu": max(1, math.ceil(int(needs.get("cpu_millis") or 1000) / 1000)),
                "ram": int(needs.get("ram_bytes") or 0),
                "duration_s": max(1, round(s["elapsed_s"])),
            }
            if gpu:
                node["gpu"] = gpu
            if nodes:
                node["after"] = [nodes[-1]["id"]]
            nodes.append(node)
        jobs.append(
            validate_job(
                f"{path}: job {job_id}",
                {
                    "schema": TRACE_SCHEMA,
                    "job": f"h{n:04d}",
                    "project": project_of(samples[0]["repo"]),
                    "class": cls,
                    "arrival_s": round((starts[job_id] - t0) / 1000, 3),
                    "nodes": nodes,
                },
            )
        )
    return jobs


def load_manifest(path: str) -> list:
    if tomllib is None:
        raise LoadError("a manifest needs Python 3.11+ (tomllib)")
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except OSError as e:
        raise LoadError(f"{path}: unreadable: {e}") from None
    except ValueError as e:
        raise LoadError(f"{path}: not TOML: {e}") from None
    for key in data:
        if key not in MANIFEST_TOP:
            raise LoadError(f"{path}: unknown key '{key}'")
    if data.get("schema") != MANIFEST_SCHEMA:
        raise LoadError(f"{path}: schema {data.get('schema')!r}, expected {MANIFEST_SCHEMA}")
    defaults = data.get("defaults", {})
    for key in defaults:
        if key not in MANIFEST_DEFAULTS:
            raise LoadError(f"{path}: [defaults]: unknown key '{key}'")
    projects = data.get("project", [])
    if not projects:
        raise LoadError(f"{path}: no [[project]]")
    jobs = []
    for n, proj in enumerate(projects, 1):
        where = f"{path}: [[project]] #{n}" + (f" ({proj['name']})" if "name" in proj else "")
        for key in proj:
            if key not in MANIFEST_PROJECT:
                raise LoadError(f"{where}: unknown key '{key}'")
        cfg = {**defaults, **proj}
        for key in ("name", "worktree"):
            if key not in cfg:
                raise LoadError(f"{where}: missing '{key}'")
        if ("run" in cfg) == ("sh" in cfg):
            raise LoadError(f"{where}: give exactly one of 'run' and 'sh'")
        if "run" in cfg and (not isinstance(cfg["run"], list) or not all(isinstance(a, str) for a in cfg["run"])):
            raise LoadError(f"{where}: 'run' must be a list of strings")
        needs = str(cfg.get("needs", "cpu=4,ram=4G"))
        timeout = parse_duration(cfg.get("timeout", "60m"))
        job = validate_job(
            where,
            {
                "job": cfg["name"],
                "project": cfg["name"],
                "class": cfg.get("class", "ci"),
                "arrival_s": cfg.get("arrival_s", 0),
                "priority": cfg.get("priority", 0),
                "wrapper": cfg.get("wrapper", "heavy"),
                "nodes": [{"id": "ci", "kind": "sleep", "duration_s": 0}],
            },
        )
        job["real"] = {
            "worktree": os.path.abspath(os.path.expanduser(cfg["worktree"])),
            "argv": cfg["run"] if "run" in cfg else ["/bin/sh", "-c", cfg["sh"]],
            "needs": needs,
            "timeout_s": timeout,
            "env_pass": list(cfg.get("env_pass", [])),
        }
        jobs.append(job)
    return jobs


# ---------------------------------------------------------------- shaping


def arrivals(jobs: list, mode: str, rate_per_min: float, seed: int) -> None:
    if mode == "storm":
        for j in jobs:
            j["arrival_s"] = 0.0
    elif mode == "poisson":
        rng = random.Random(seed)
        t = 0.0
        for j in jobs:
            j["arrival_s"] = round(t, 3)
            t += rng.expovariate(rate_per_min / 60.0)
    elif mode != "trace":
        raise LoadError(f"unknown arrival mode {mode!r}")


def node_timeout(node: dict, scale: float) -> int:
    if "timeout_s" in node:
        return max(1, math.ceil(node["timeout_s"] * scale))
    return math.ceil(node["duration_s"] * scale * 1.5) + 60


def stress_argv(node: dict, scratch: str, scale: float) -> list:
    """The stress-ng (or sleep) argv of a synthetic node."""
    d = max(1, math.ceil(node["duration_s"] * scale))
    kind = node["kind"]
    if kind in ("gpu_stub", "sleep"):
        return ["sleep", str(d)]
    cpu = int(node.get("cpu", 1))
    ram = parse_bytes(node.get("ram", 0))
    argv = ["stress-ng", "--quiet", "--timeout", f"{d}s"]
    if cpu > 0:
        argv += ["--cpu", str(cpu)]
    if kind == "trial":
        argv += ["--cpu-load", "100"]
    if ram > 0:
        # 90% of the declared peak: the rest is stress-ng's own footprint.
        argv += [
            "--vm",
            "1",
            "--vm-bytes",
            fmt_bytes(max(1 << 20, ram * 9 // 10 // (1 << 20) * (1 << 20))),
            "--vm-keep",
        ]
    if kind in ("test", "gate"):
        io = parse_bytes(node.get("io_bytes", "256M"))
        argv += ["--iomix", "1", "--iomix-bytes", fmt_bytes(io), "--temp-path", scratch]
    return argv


def needs_of(node: dict) -> str:
    parts = [f"cpu={int(node.get('cpu', 1))}"]
    ram = parse_bytes(node.get("ram", 0))
    if ram:
        parts.append(f"ram={fmt_bytes(ram)}")
    if node["kind"] == "gpu_stub":
        parts.append(f"gpu={int(node.get('gpu', 1))}")
    return ",".join(parts)


def plan_nodes(job: dict, scratch: str, scale: float, gpu_stub: bool) -> list:
    """(id, after, argv, needs, timeout_s, label) per node, GPU stubs dropped unless asked."""
    if "real" in job:
        r = job["real"]
        return [("ci", [], r["argv"], r["needs"], r["timeout_s"], f"{job['project']}:ci", r["worktree"])]
    out = []
    dropped = set()
    for node in job["nodes"]:
        if node["kind"] == "gpu_stub" and not gpu_stub:
            dropped.add(node["id"])
            continue
        after = [a for a in node.get("after", []) if a not in dropped]
        out.append(
            (
                node["id"],
                after,
                stress_argv(node, scratch, scale),
                needs_of(node),
                node_timeout(node, scale),
                f"{job['project']}:{node['id']}",
                scratch,
            )
        )
    return out


def toml_str(s: str) -> str:
    return json.dumps(s, ensure_ascii=True)


def toml_list(items) -> str:
    return "[" + ", ".join(toml_str(x) for x in items) + "]"


def render_toml(job: dict, nodes: list, source: str, pools=()) -> str:
    lines = [
        f"# Generated by scripts/responsiveness/load.py (arm blut) from {source}; do not edit.",
        f"# job {job['job']}, project {job['project']}, class {job['class']}"
        + (", trial-like" if job["trial"] else "")
        + f", arrival {job['arrival_s']:g}s.",
        "# A node's timeout cancels it; blut's hard limit is 30 s later.",
    ]
    if pools:
        lines.append(
            f"# Each node also takes one slot of {', '.join(pools)} (--pool, wrapper {job['wrapper']}: the S5 shim's)."
        )
    lines += [
        "version = 1",
        "",
    ]
    env_pass = (job.get("real") or {}).get("env_pass") or []
    if env_pass:
        lines += ["[defaults]", f"env_pass = {toml_list(env_pass)}", ""]
    for nid, after, argv, needs, timeout, label, cwd in nodes:
        lines.append("[[node]]")
        lines.append(f"id = {toml_str(nid)}")
        lines.append(f"run = {toml_list(argv)}")
        if after:
            lines.append(f"after = {toml_list(after)}")
        lines.append(f"needs = {toml_str(needs)}")
        lines.append(f"timeout = {toml_str(str(timeout) + 's')}")
        lines.append(f"cwd = {toml_str(cwd)}")
        lines.append(f"label = {toml_str(label)}")
        lines.append("")
    return "\n".join(lines)


def render_script(job: dict, nodes: list, source: str, wait_s: int) -> str:
    env, prog = WRAPPERS[job["wrapper"]]
    wrap = (["env"] + env if env else []) + [f'"$W/{prog}"']
    out = [
        "#!/usr/bin/env bash",
        f"# Generated by scripts/responsiveness/load.py (arm wrappers) from {source}; do not edit.",
        f"# job {job['job']}, project {job['project']}, class {job['class']}, wrapper {job['wrapper']}"
        + (", trial-like" if job["trial"] else "")
        + f", arrival {job['arrival_s']:g}s.",
        "# Each node starts through the wrapper once the nodes it follows exited 0",
        "# (a failed one stops only its dependants, as a blut run DAG file does),",
        "# under timeout -k 30, blut's soft and hard limits.",
        "set -u",
        "W=${BLUT_RESP_WRAPPERS:-$HOME/.local/bin}",
        f"export HEAVY_WAIT=${{HEAVY_WAIT:-{wait_s}}}",
        f'D=$(mktemp -d "${{TMPDIR:-/tmp}}/blut-resp-{job["job"]}.XXXXXX") || exit 2',
        "trap 'rm -rf \"$D\"' EXIT",
        "node() {",
        "  local id=$1 cwd=$2; shift 2",
        "  local deps=()",
        '  while [ "$1" != -- ]; do deps+=("$1"); shift; done',
        "  shift",
        '  for dep in ${deps[@]+"${deps[@]}"}; do',
        '    while [ ! -e "$D/$dep.rc" ]; do sleep 0.5; done',
        '    if [ "$(cat "$D/$dep.rc")" != 0 ]; then',
        '      echo "node $id: $dep failed, not started" >&2',
        '      echo upstream > "$D/$id.rc"',
        "      return",
        "    fi",
        "  done",
        '  mkdir -p "$cwd"',
        '  (cd "$cwd" && "$@")',
        '  echo $? > "$D/$id.rc.tmp" && mv "$D/$id.rc.tmp" "$D/$id.rc"',
        "}",
    ]
    for nid, after, argv, _needs, timeout, _label, cwd in nodes:
        cmd = " ".join(wrap + ["timeout", "-k", "30", f"{timeout}s"] + [shlex.quote(a) for a in argv])
        deps = " ".join(shlex.quote(a) for a in after)
        out.append(f"node {nid} {shlex.quote(cwd)} {deps + ' ' if deps else ''}-- {cmd} &")
    out += [
        "wait",
        "rc=0",
        f"for id in {' '.join(n[0] for n in nodes)}; do",
        '  [ "$(cat "$D/$id.rc" 2>/dev/null)" = 0 ] || rc=1',
        "done",
        "exit $rc",
        "",
    ]
    return "\n".join(out)


def emit(args) -> int:
    forbid = DEFAULT_FORBID + tuple(args.forbid or ())
    scratch_root = check_scratch(args.scratch or default_scratch(), forbid)
    if args.manifest:
        jobs = load_manifest(args.manifest)
        source = os.path.basename(args.manifest)
    elif args.trace:
        jobs = load_trace(args.trace)
        source = os.path.basename(args.trace)
    else:
        raise LoadError("give --trace or --manifest")
    if args.wrapper_pools and args.arm != "blut":
        raise LoadError("--wrapper-pools is the blut arm's: the wrappers take their slots themselves")
    arrivals(jobs, args.arrival, args.rate, args.seed)
    scale = args.time_scale
    wait_s = parse_duration(args.wait)
    jobs_dir = os.path.join(args.out, "jobs")
    os.makedirs(jobs_dir, exist_ok=True)
    records = []
    for job in jobs:
        scratch = os.path.join(scratch_root, job["job"])
        nodes = plan_nodes(job, scratch, scale, args.gpu_stub)
        stem = f"blut-resp-{job['job']}"
        if args.arm == "blut":
            rel = os.path.join("jobs", stem + ".toml")
            pools = WRAPPER_POOLS[job["wrapper"]] if args.wrapper_pools else ()
            text = render_toml(job, nodes, source, pools)
            argv = [args.blut, "run", "--class", job["class"], "--project", job["project"], "--wait", args.wait]
            # `--pool` adds one slot of the pool to every node that declares
            # needs, and every node here does (docs/GENERAL_RUNNER.md).
            for pool in pools:
                argv += ["--pool", pool]
            if job["priority"]:
                argv += ["--priority", str(job["priority"])]
            if job["freezable"]:
                argv.append("--freezable")
            argv.append(rel)
        else:
            rel = os.path.join("jobs", stem + ".sh")
            text = render_script(job, nodes, source, wait_s)
            argv = ["bash", rel]
        with open(os.path.join(args.out, rel), "w", encoding="utf-8") as f:
            f.write(text)
        records.append(
            {
                "schema": LAUNCH_SCHEMA,
                "arm": args.arm,
                "job": job["job"],
                "name": stem,
                "project": job["project"],
                "class": job["class"],
                "priority": job["priority"],
                "trial": job["trial"],
                "freezable": job["freezable"],
                "wrapper": job["wrapper"] if args.arm == "wrappers" else None,
                "arrival_s": round(job["arrival_s"] * scale, 3),
                "nodes": [n[0] for n in nodes],
                "scratch": sorted({n[6] for n in nodes}) if "real" not in job else [],
                "file": rel,
                "argv": argv,
            }
        )
    records.sort(key=lambda r: (r["arrival_s"], r["job"]))
    with open(os.path.join(args.out, "launch.jsonl"), "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
    print(f"load: {len(records)} job(s), arm {args.arm}, into {args.out}", file=sys.stderr)
    return 0


# ---------------------------------------------------------------- replay


def replay(args) -> int:
    path = os.path.join(args.dir, "launch.jsonl")
    records = [rec for _, rec in read_lines(path)]
    for rec in records:
        if rec.get("schema") != LAUNCH_SCHEMA:
            raise LoadError(f"{path}: unknown schema {rec.get('schema')!r}")
    if args.dry_run:
        for rec in records:
            print(f"+{rec['arrival_s']:g}s {rec['job']} ({rec['class']}): {shlex.join(rec['argv'])}")
        return 0
    stop = {"now": False}

    def on_term(_sig, _frame):
        stop["now"] = True

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    logs = os.path.join(args.dir, "logs")
    os.makedirs(logs, exist_ok=True)
    start = time.monotonic()
    running = {}
    results = []
    pending = list(records)
    out = open(os.path.join(args.dir, "results.jsonl"), "a", encoding="utf-8")

    def reap(rec, proc, started_ms):
        code = proc.wait()
        result = {
            "schema": RESULT_SCHEMA,
            "job": rec["job"],
            "arm": rec["arm"],
            "class": rec["class"],
            "submit_unix_ms": started_ms,
            "end_unix_ms": int(time.time() * 1000),
            "exit": code,
        }
        results.append(result)
        out.write(json.dumps(result, sort_keys=True) + "\n")
        out.flush()

    try:
        while (pending or running) and not stop["now"]:
            now = time.monotonic() - start
            while pending and pending[0]["arrival_s"] <= now:
                rec = pending.pop(0)
                for d in rec.get("scratch", []):
                    os.makedirs(d, exist_ok=True)
                log = open(os.path.join(logs, rec["job"] + ".log"), "w", encoding="utf-8")
                proc = subprocess.Popen(rec["argv"], cwd=args.dir, stdout=log, stderr=subprocess.STDOUT)
                log.close()
                running[rec["job"]] = (rec, proc, int(time.time() * 1000))
            for job, (rec, proc, started) in list(running.items()):
                if proc.poll() is not None:
                    reap(rec, proc, started)
                    del running[job]
            time.sleep(0.2)
        if stop["now"]:
            for _rec, proc, _ in running.values():
                if proc.poll() is None:
                    proc.send_signal(signal.SIGTERM)
            deadline = time.monotonic() + args.grace
            for _rec, proc, _ in running.values():
                try:
                    proc.wait(timeout=max(0.1, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    proc.kill()
            for rec, proc, started in running.values():
                reap(rec, proc, started)
            return 130
    finally:
        out.close()
    return 0 if all(r["exit"] == 0 for r in results) else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("emit", help="write job files and launch.jsonl")
    e.add_argument("--trace", help="a blut.resp-trace/v1 trace or a durations.jsonl history")
    e.add_argument("--manifest", help="a projects manifest (real mode)")
    e.add_argument("--arm", choices=("blut", "wrappers"), default="blut")
    e.add_argument("--out", required=True)
    e.add_argument("--scratch", help="stress-ng scratch root (default ~/.cache/blut-resp/scratch)")
    e.add_argument("--forbid", action="append", help="another root scratch may not be under (/mnt/4tb always is)")
    e.add_argument("--arrival", choices=("trace", "storm", "poisson"), default="trace")
    e.add_argument("--rate", type=float, default=6.0, help="poisson arrivals per minute")
    e.add_argument("--seed", type=int, default=1)
    e.add_argument("--time-scale", type=float, default=1.0, help="multiply every duration and arrival")
    e.add_argument("--gpu-stub", action="store_true", help="a GPU is free: emit the trial's command_gpu stub")
    e.add_argument("--blut", default="blut")
    e.add_argument("--wait", default="2h", help="how long a node may wait for admission (both arms)")
    e.add_argument(
        "--wrapper-pools",
        action="store_true",
        help="arm blut: each job takes the heavy-* pool slots the S5 shim takes for its wrapper (--pool)",
    )
    r = sub.add_parser("replay", help="start launch.jsonl's jobs at their arrival offsets")
    r.add_argument("--dir", required=True)
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--grace", type=float, default=60.0, help="seconds jobs get to end after SIGTERM")
    args = p.parse_args(argv)
    try:
        return emit(args) if args.cmd == "emit" else replay(args)
    except LoadError as err:
        print(f"load: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
