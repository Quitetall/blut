#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The bake-off's job side: one schedule, replayed through either arm.

Subcommands (docs/BAKEOFF.md):

- ``plan``: print each submission of a schedule and the exact command it
  starts in arm W (today's wrappers) or arm B (blut through the S5 shims).
  Both arms get the same submissions in the same order; only the wrapper
  differs. On a trace schedule, arm B's ``blut run`` takes the heavy-* pool
  slots the shim would (``--pool``) whenever the schedule also runs arm W.
- ``prepare``: make one shared clone per (project, commit) under the jobs
  file's ``work_root``, detached at the commit. The owner's checkouts gain no
  worktree entries.
- ``replay``: start the submissions at their offsets, wait for all of them,
  and write ``jobs.jsonl`` (``blut.bakeoff-job/v1``), one record each: submit,
  start (from ``stamp.sh``) and end times, exit status, test counts, the unit
  the command ran in with its limits, and the driver's own CPU time.
- ``wlat``: a 4 KiB write + fdatasync every 2 s in a directory (the
  /mnt/4tb write latency of the resource-safety criterion).
- ``metrics``: fold a run directory's samples and write latencies over its
  load phase into ``metrics.json`` (``blut.bakeoff-metrics/v1``).
- ``info``: a schedule's run-level settings as shell assignments, for
  run.sh: which arms run, the participation profile, the frame-time probe and
  the broker.toml overlay (docs/BAKEOFF.md, "Participation").
- ``cluster-setup`` and ``cluster-snapshot``: a two-node schedule's nodes
  (docs/BAKEOFF.md, "Two nodes", PT-PROOF2): each node's scratch state,
  broker.toml and environment, and, after the load, the participation
  profile each node had in force.

Exit codes: 0 done; 1 a replayed job failed; 2 bad input, a refused path or
an incomplete run.
"""

from __future__ import annotations

import argparse
import json
import os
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

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.dirname(os.path.dirname(HERE))
LOAD_PY = os.path.join(TREE, "scripts", "responsiveness", "load.py")
SHIMS = os.path.join(TREE, "contrib", "wrappers")
STAMP = os.path.join(HERE, "stamp.sh")

JOBS_SCHEMA = "blut.bakeoff-jobs/v1"
SCHEDULE_SCHEMA = "blut.bakeoff-schedule/v1"
JOB_RECORD_SCHEMA = "blut.bakeoff-job/v1"
WLAT_SCHEMA = "blut.bakeoff-wlat/v1"
METRICS_SCHEMA = "blut.bakeoff-metrics/v1"
# W: today's wrappers. B: blut, on one node. C: blut over a cluster of
# nodes (a two-node schedule, docs/BAKEOFF.md "Two nodes").
ARMS = ("W", "B", "C")
CLASSES = ("ci", "batch")
# wrapper name -> (extra env, program). The same table as load.py's.
WRAPPERS = {
    "heavy": ({}, "heavy"),
    "heavy:4tb": ({"HEAVY_POOL": "4tb"}, "heavy"),
    "heavy:wd": ({"HEAVY_POOL": "wd"}, "heavy"),
    "oneoff": ({}, "oneoff"),
    "priority-build": ({}, "priority-build"),
}
JOBS_TOP = {"schema", "work_root", "job"}
JOB_KEYS = {"project", "source", "commit", "wrapper", "class", "timeout", "run", "sh", "env", "needs_extra", "expect"}
EXPECTS = ("same", "oom_under_blut")
SCHEDULE_TOP = {
    "schema",
    "name",
    "description",
    "kind",
    "window",
    "submit",
    "trace",
    "time_scale",
    # Participation schedules (PT-PROOF, docs/BAKEOFF.md "Participation").
    "arms",
    "profile",
    "broker_extra",
    "frametime",
    # Two-node schedules (PT-PROOF2, docs/BAKEOFF.md "Two nodes").
    "cluster",
}
CLUSTER_KEYS = {"placement", "node"}
CLUSTER_NODE_KEYS = {"name", "profile"}
# split: job i of the trace (in arrival order) runs on node i mod N, pinned
# there with `launch = "ssh:<node>"` (node 0, the submitter, runs its jobs
# locally). auto: every plan node says `launch = "auto"` and blut places it.
PLACEMENTS = ("split", "auto")
NODE_NAME_RE = re.compile(r"^[a-z][a-z0-9-]{0,30}$")
NODES_SCHEMA = "blut.bakeoff-nodes/v1"
FRAMETIME_KEYS = {"hz", "work_fraction"}
# The profiles `blut host presence set` can force. P6's named profiles join
# when PT-GAME gives them a way to be forced.
PROFILES = ("present", "away")
SUBMIT_KEYS = {"id", "at", "agent", "job", "commit", "ref", "generation"}
ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
ENV_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# The B arm's blut state lives under the run's state directory, never the
# owner's ~/.config, ~/.local/state or ~/.local/share.
STATE_ENV = {
    "BLUT_BROKER_CONFIG": "broker.toml",
    "BLUT_ADMISSION_DIR": "admission",
    "BLUT_EXP_STATE_DIR": "exp",
    "BLUT_REGISTRY_DB": "registry.db",
    "LAMU_TRAIN_DATA_DIR": "lamu/data",
    "LAMU_TRAIN_JOBS_DIR": "lamu/jobs",
    "XDG_CONFIG_HOME": "xdg/config",
    "XDG_DATA_HOME": "xdg/data",
    "XDG_STATE_HOME": "xdg/state",
    "XDG_CACHE_HOME": "xdg/cache",
}
LIMIT_PROPS = ("Slice", "MemoryMax", "MemoryHigh", "MemorySwapMax", "CPUWeight", "IOWeight")


class BakeoffError(Exception):
    """Bad input, a refused path or an incomplete run: exit 2."""


# ---------------------------------------------------------------- input


def parse_duration(text) -> int:
    m = re.fullmatch(r"\s*(\d+)\s*([smh])\s*", str(text))
    if not m:
        raise BakeoffError(f"not a duration (units required: s, m or h): {text!r}")
    return int(m.group(1)) * {"s": 1, "m": 60, "h": 3600}[m.group(2)]


def read_toml(path: str) -> dict:
    if tomllib is None:
        raise BakeoffError("needs Python 3.11+ (tomllib)")
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except OSError as e:
        raise BakeoffError(f"{path}: unreadable: {e}") from None
    except ValueError as e:
        raise BakeoffError(f"{path}: not TOML: {e}") from None


def unknown(where: str, table: dict, allowed: set) -> None:
    extra = sorted(set(table) - allowed)
    if extra:
        raise BakeoffError(f"{where}: unknown key(s) {extra}")


def load_jobs(path: str) -> dict:
    data = read_toml(path)
    unknown(path, data, JOBS_TOP)
    if data.get("schema") != JOBS_SCHEMA:
        raise BakeoffError(f"{path}: schema {data.get('schema')!r}, expected {JOBS_SCHEMA}")
    work_root = data.get("work_root")
    if not isinstance(work_root, str) or not os.path.isabs(work_root):
        raise BakeoffError(f"{path}: work_root must be an absolute path")
    jobs = {}
    for jid, job in (data.get("job") or {}).items():
        where = f"{path}: [job.{jid}]"
        if not ID_RE.match(jid):
            raise BakeoffError(f"{where}: id must match {ID_RE.pattern}")
        unknown(where, job, JOB_KEYS)
        if ("run" in job) == ("sh" in job):
            raise BakeoffError(f"{where}: give exactly one of 'run' and 'sh'")
        if "run" in job and (not isinstance(job["run"], list) or not all(isinstance(a, str) for a in job["run"])):
            raise BakeoffError(f"{where}: 'run' must be a list of strings")
        if not ID_RE.match(str(job.get("project", ""))):
            raise BakeoffError(f"{where}: 'project' must match {ID_RE.pattern}")
        wrapper = job.get("wrapper", "heavy")
        if wrapper not in WRAPPERS:
            raise BakeoffError(f"{where}: wrapper {wrapper!r} is not one of {sorted(WRAPPERS)}")
        cls = job.get("class", "ci")
        if cls not in CLASSES:
            raise BakeoffError(f"{where}: class {cls!r} is not one of {CLASSES}")
        expect = job.get("expect", "same")
        if expect not in EXPECTS:
            raise BakeoffError(f"{where}: expect {expect!r} is not one of {EXPECTS}")
        if ("source" in job) != ("commit" in job):
            raise BakeoffError(f"{where}: 'source' and 'commit' go together")
        if "commit" in job and not SHA_RE.match(job["commit"]):
            raise BakeoffError(f"{where}: commit must be a full 40-hex sha")
        env = job.get("env", {})
        for name, value in env.items():
            if not ENV_RE.match(name) or not isinstance(value, str):
                raise BakeoffError(f"{where}: env {name!r} must be a variable name with a string value")
        jobs[jid] = {
            "id": jid,
            "project": job["project"],
            "source": job.get("source"),
            "commit": job.get("commit"),
            "wrapper": wrapper,
            "class": cls,
            "timeout_s": parse_duration(job.get("timeout", "60m")),
            "argv": job["run"] if "run" in job else ["/bin/sh", "-c", job["sh"]],
            "env": dict(env),
            "needs_extra": str(job.get("needs_extra", "")),
            "expect": expect,
        }
    if not jobs:
        raise BakeoffError(f"{path}: no [job.<id>]")
    return {"work_root": work_root, "jobs": jobs}


def participation(path: str, data: dict, sched: dict) -> None:
    """The run-level keys of a participation schedule, checked into ``sched``.

    ``arms`` (default both) says which arms run; ``profile`` forces blut's
    presence to that profile for the whole run and needs ``arms = ["B"]``
    (only blut has profiles); ``broker_extra`` is a TOML file appended to arm
    B's broker.toml (the profile definitions); ``[frametime]`` starts the
    frame-time probe beside the S6 probe.
    """
    arms = data.get("arms", ["W", "B"])
    if not isinstance(arms, list) or not arms or any(a not in ARMS for a in arms) or len(set(arms)) != len(arms):
        raise BakeoffError(f"{path}: arms must be a non-empty list of {list(ARMS)} without repeats")
    sched["arms"] = [a for a in ARMS if a in arms]
    sched["cluster"] = cluster(path, data, sched)
    profile = data.get("profile")
    if profile is not None:
        if profile not in PROFILES:
            raise BakeoffError(f"{path}: profile must be one of {list(PROFILES)}")
        if sched["arms"] != ["B"]:
            raise BakeoffError(f"{path}: a profile is blut's: it needs arms = [\"B\"]")
    sched["profile"] = profile
    extra = data.get("broker_extra")
    if extra is not None:
        if not isinstance(extra, str):
            raise BakeoffError(f"{path}: broker_extra names a file")
        if "B" not in sched["arms"]:
            raise BakeoffError(f"{path}: broker_extra is arm B's; arms has no B")
        extra = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(path)), extra))
        if not os.path.isfile(extra):
            raise BakeoffError(f"{path}: broker_extra {extra} does not exist")
        read_toml(extra)
    sched["broker_extra"] = extra
    ft = data.get("frametime")
    if ft is not None:
        if not isinstance(ft, dict):
            raise BakeoffError(f"{path}: [frametime] is a table")
        unknown(f"{path}: [frametime]", ft, FRAMETIME_KEYS)
        hz = ft.get("hz", 144)
        frac = ft.get("work_fraction", 0.5)
        if not isinstance(hz, (int, float)) or not 1 <= hz <= 1000:
            raise BakeoffError(f"{path}: [frametime] hz must be 1..1000")
        if not isinstance(frac, (int, float)) or not 0 < frac < 1:
            raise BakeoffError(f"{path}: [frametime] work_fraction must be between 0 and 1")
        ft = {"hz": float(hz), "work_fraction": float(frac)}
    sched["frametime"] = ft


def cluster(path: str, data: dict, sched: dict):
    """A two-node schedule's ``[cluster]``, or None (docs/BAKEOFF.md "Two nodes").

    ``[cluster]`` names the nodes, the first being the submitter, each with
    the participation profile it runs under (P4: its own), and how arm C
    spreads the trace's jobs over them (``placement``). Arm B runs the same
    schedule on the first node alone, under the same profile. Such a schedule
    runs arms B and C and nothing else; its profiles are the nodes', so a
    top-level ``profile`` is refused, and ``broker_extra`` must define them.
    """
    table = data.get("cluster")
    if table is None:
        if "C" in sched["arms"]:
            raise BakeoffError(f"{path}: arm C runs over a cluster: it needs [cluster]")
        return None
    if not isinstance(table, dict):
        raise BakeoffError(f"{path}: [cluster] is a table")
    unknown(f"{path}: [cluster]", table, CLUSTER_KEYS)
    if sched["arms"] != ["B", "C"]:
        raise BakeoffError(f'{path}: a [cluster] schedule compares one node with the cluster: arms = ["B", "C"]')
    if data.get("kind") != "trace":
        raise BakeoffError(f"{path}: a [cluster] schedule replays a trace (kind = \"trace\")")
    if data.get("profile") is not None:
        raise BakeoffError(f"{path}: in a [cluster] schedule each [[cluster.node]] has its own profile; drop the top-level one")
    if data.get("broker_extra") is None:
        raise BakeoffError(f"{path}: a [cluster] schedule needs broker_extra, the file that defines its profiles")
    placement = table.get("placement", "split")
    if placement not in PLACEMENTS:
        raise BakeoffError(f"{path}: [cluster] placement must be one of {list(PLACEMENTS)}")
    nodes = table.get("node")
    if not isinstance(nodes, list) or len(nodes) < 2:
        raise BakeoffError(f"{path}: [cluster] needs at least two [[cluster.node]]")
    out = []
    for n, node in enumerate(nodes, 1):
        where = f"{path}: [[cluster.node]] #{n}"
        if not isinstance(node, dict):
            raise BakeoffError(f"{where}: is a table")
        unknown(where, node, CLUSTER_NODE_KEYS)
        name = node.get("name")
        if not isinstance(name, str) or not NODE_NAME_RE.match(name):
            raise BakeoffError(f"{where}: name must match {NODE_NAME_RE.pattern}")
        if name in (o["name"] for o in out):
            raise BakeoffError(f"{where}: duplicate name {name!r}")
        profile = node.get("profile")
        if profile not in PROFILES:
            raise BakeoffError(f"{where}: profile must be one of {list(PROFILES)}")
        out.append({"name": name, "profile": profile})
    return {"placement": placement, "nodes": out}


def load_schedule(path: str, jobs: dict) -> dict:
    data = read_toml(path)
    unknown(path, data, SCHEDULE_TOP)
    if data.get("schema") != SCHEDULE_SCHEMA:
        raise BakeoffError(f"{path}: schema {data.get('schema')!r}, expected {SCHEDULE_SCHEMA}")
    kind = data.get("kind")
    sched = {
        "name": str(data.get("name") or ""),
        "kind": kind,
        "window_s": parse_duration(data.get("window", "90m")),
        "path": os.path.abspath(path),
    }
    if not ID_RE.match(sched["name"]):
        raise BakeoffError(f"{path}: name must match {ID_RE.pattern}")
    participation(path, data, sched)
    if kind == "trace":
        if "submit" in data:
            raise BakeoffError(f"{path}: a trace schedule has no [[submit]]")
        trace = data.get("trace")
        if not isinstance(trace, str):
            raise BakeoffError(f"{path}: a trace schedule names its trace")
        sched["trace"] = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(path)), trace))
        sched["time_scale"] = float(data.get("time_scale", 1.0))
        if not os.path.isfile(sched["trace"]):
            raise BakeoffError(f"{path}: trace {sched['trace']} does not exist")
        return sched
    if kind != "jobs":
        raise BakeoffError(f"{path}: kind {kind!r} is not 'jobs' or 'trace'")
    if "trace" in data or "time_scale" in data:
        raise BakeoffError(f"{path}: 'trace' and 'time_scale' belong to a trace schedule")
    subs = []
    seen = set()
    for n, sub in enumerate(data.get("submit") or [], 1):
        where = f"{path}: [[submit]] #{n}"
        unknown(where, sub, SUBMIT_KEYS)
        sid = str(sub.get("id", ""))
        if not ID_RE.match(sid) or sid in seen:
            raise BakeoffError(f"{where}: bad or duplicate id {sid!r}")
        seen.add(sid)
        jid = sub.get("job")
        if jid not in jobs:
            raise BakeoffError(f"{where}: job {jid!r} is not in the jobs file")
        job = jobs[jid]
        at = sub.get("at", 0)
        if not isinstance(at, (int, float)) or at < 0:
            raise BakeoffError(f"{where}: 'at' must be seconds >= 0")
        commit = sub.get("commit", job["commit"])
        if commit is not None and not SHA_RE.match(commit):
            raise BakeoffError(f"{where}: commit must be a full 40-hex sha")
        if commit is not None and job["source"] is None:
            raise BakeoffError(f"{where}: job {jid} has no source to check a commit out of")
        if ("ref" in sub) != ("generation" in sub):
            raise BakeoffError(f"{where}: 'ref' and 'generation' go together")
        gen = sub.get("generation")
        if gen is not None and (not isinstance(gen, int) or gen < 1):
            raise BakeoffError(f"{where}: generation must be a whole number >= 1")
        if gen is not None and job["class"] != "ci":
            raise BakeoffError(f"{where}: only class ci work is superseded")
        subs.append(
            {
                "id": sid,
                "at": float(at),
                "agent": str(sub.get("agent", "")),
                "job": jid,
                "commit": commit,
                "ref": sub.get("ref"),
                "generation": gen,
            }
        )
    if not subs:
        raise BakeoffError(f"{path}: no [[submit]]")
    subs.sort(key=lambda s: (s["at"], s["id"]))
    # A submission is a supersede victim when a later one of the same job and
    # ref carries a higher generation (docs/HOST_SCHEDULING.md, S3-supersede).
    for s in subs:
        s["victim_of"] = None
        if s["generation"] is None:
            continue
        for later in subs:
            if (
                later["job"] == s["job"]
                and later["ref"] == s["ref"]
                and (later["generation"] or 0) > s["generation"]
                and later["at"] >= s["at"]
            ):
                s["victim_of"] = later["id"]
                break
    sched["submits"] = subs
    return sched


# ---------------------------------------------------------------- commands


def clone_dir(work_root: str, project: str, commit: str) -> str:
    return os.path.join(work_root, f"{project}-{commit[:12]}")


def env_pass(job: dict) -> str:
    """The job's own variables, named for the shim's HEAVY_ENV_PASS so blut passes them."""
    return " ".join(sorted(job["env"]))


def command(arm: str, sub: dict, job: dict, paths: dict) -> tuple:
    """(cwd, env assignments, argv) of one submission in one arm."""
    wrap_env, prog = WRAPPERS[job["wrapper"]]
    env = {}
    if job["env"]:
        env["HEAVY_ENV_PASS"] = env_pass(job)
    env.update(wrap_env)
    env.update(job["env"])
    if arm == "W":
        program = os.path.join(paths["wrappers_dir"], prog)
    else:
        state = paths["state"]
        env["PATH"] = f"{paths['bindir']}:{paths['path']}"
        env["HEAVY_CLASS"] = job["class"]
        for name, rel in STATE_ENV.items():
            env[name] = os.path.join(state, rel)
        if sub["generation"] is not None:
            env["BAKEOFF_SUPERSEDE_KEY"] = f"{job['project']}/{job['id']}"
            env["BAKEOFF_SUPERSEDE_REF"] = sub["ref"]
            env["BAKEOFF_GENERATION"] = str(sub["generation"])
        if job["needs_extra"]:
            env["BAKEOFF_NEEDS_EXTRA"] = job["needs_extra"]
        program = os.path.join(paths["bindir"], prog)
    if sub["commit"]:
        cwd = clone_dir(paths["work_root"], job["project"], sub["commit"])
    else:
        cwd = os.path.join(paths["scratch"], sub["id"])
    stamp = os.path.join(paths["records"], sub["id"] + ".stamp")
    argv = [program, STAMP, stamp, "--", "timeout", "-k", "30", f"{job['timeout_s']}s", *job["argv"]]
    return cwd, env, argv


def run_paths(state: str, run_dir: str, wrappers_dir: str) -> dict:
    state = os.path.abspath(state)
    run_dir = os.path.abspath(run_dir)
    return {
        "state": state,
        "bindir": os.path.join(state, "bin"),
        "records": os.path.join(run_dir, "records"),
        "scratch": os.path.join(run_dir, "scratch"),
        "wrappers_dir": os.path.abspath(os.path.expanduser(wrappers_dir)),
        "path": "$PATH",
    }


def cap_slices(broker: dict) -> list:
    """The slices a broker.toml runs work in or caps (``[queue.slices]``,
    ``[presence] slice``) and their parents, which systemd nests them under:
    every slice a participation cap of that broker can sit on (PT-CAP)."""
    names = set((broker.get("queue") or {}).get("slices", {}).values())
    names.add((broker.get("presence") or {}).get("slice"))
    out = set()
    for name in names:
        if isinstance(name, str) and name.endswith(".slice") and len(name) > len(".slice"):
            parts = name[: -len(".slice")].split("-")
            out.update("-".join(parts[:i]) + ".slice" for i in range(1, len(parts) + 1))
    return sorted(out)


def info(args) -> int:
    """A schedule's run-level settings as ``name=value`` shell lines."""
    jobs = load_jobs(args.jobs)
    sched = load_schedule(args.schedule, jobs["jobs"])
    ft = sched["frametime"] or {}
    broker = read_toml(os.path.join(HERE, "broker.candidate.toml"))
    if sched["broker_extra"]:
        with open(os.path.join(HERE, "broker.candidate.toml"), encoding="utf-8") as f:
            text = f.read()
        with open(sched["broker_extra"], encoding="utf-8") as f:
            text += "\n" + f.read()
        try:
            broker = tomllib.loads(text)
        except ValueError as e:
            raise BakeoffError(f"{sched['broker_extra']}: arm B's broker.toml is not TOML: {e}") from None
    values = {
        # The slices arm B's broker.toml runs work in or caps, and their
        # parents: run.sh refuses a run while one has a set-property drop-in
        # of a capped property.
        "sched_cap_slices": " ".join(cap_slices(broker)),
        "sched_arms": " ".join(sched["arms"]),
        "sched_profile": sched["profile"] or "",
        "sched_broker_extra": sched["broker_extra"] or "",
        "sched_frametime_hz": f"{ft['hz']:g}" if ft else "",
        "sched_frametime_work": f"{ft['work_fraction']:g}" if ft else "",
        "sched_window_s": str(sched["window_s"]),
        # A two-node schedule (docs/BAKEOFF.md "Two nodes"): its placement and
        # its nodes' names and profiles, in order, the submitter first.
        "sched_placement": (sched["cluster"] or {}).get("placement", ""),
        "sched_nodes": " ".join(n["name"] for n in (sched["cluster"] or {}).get("nodes", [])),
        "sched_node_profiles": " ".join(n["profile"] for n in (sched["cluster"] or {}).get("nodes", [])),
    }
    for k, v in values.items():
        print(f"{k}={shlex.quote(v)}")
    return 0


def plan(args) -> int:
    jobs = load_jobs(args.jobs)
    sched = load_schedule(args.schedule, jobs["jobs"])
    arms = sched["arms"] if args.arm == "both" else (args.arm,)
    print(f"# schedule {sched['name']} ({sched['kind']}), window {sched['window_s']}s")
    if sched["profile"]:
        print(f"# profile {sched['profile']}: arm B's presence is forced to it for the whole run")
    if sched["broker_extra"]:
        print(f"# arm B's broker.toml: broker.candidate.toml + {os.path.basename(sched['broker_extra'])}")
    if sched["frametime"]:
        ft = sched["frametime"]
        print(f"# frame-time probe: {ft['hz']:g} Hz, work {ft['work_fraction']:g} of each frame")
    if sched["cluster"]:
        c = sched["cluster"]
        nodes = ", ".join(f"{n['name']} ({n['profile']})" for n in c["nodes"])
        print(f"# cluster: {nodes}; arm B runs on {c['nodes'][0]['name']} alone, arm C places by {c['placement']}")
    for arm in arms:
        run_dir = os.path.join(args.work, f"rN-{arm}")
        paths = run_paths(os.path.join(run_dir, "state"), run_dir, args.wrappers_dir)
        paths["work_root"] = jobs["work_root"]
        print(f"## arm {arm}")
        if sched["kind"] == "trace":
            for line in trace_plan(arm, sched, paths, args):
                print(line)
            continue
        for sub in sched["submits"]:
            job = jobs["jobs"][sub["job"]]
            cwd, env, argv = command(arm, sub, job, paths)
            tag = f"gen {sub['generation']} of {sub['ref']}" if sub["generation"] else "-"
            victim = f", superseded by {sub['victim_of']}" if sub["victim_of"] else ""
            commit = sub["commit"][:12] if sub["commit"] else "-"
            print(f"+{sub['at']:g}s {sub['id']} {sub['job']}@{commit} [{job['class']}; {tag}{victim}]")
            envs = "".join(f"{k}={shlex.quote(v) if k != 'PATH' else v} " for k, v in env.items())
            print(f"  (cd {shlex.quote(cwd)} && env {envs}{shlex.join(argv)})")
    return 0


def trace_plan(arm: str, sched: dict, paths: dict, args) -> list:
    """Emit the trace into a temporary directory and list its launches."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="blut-bakeoff-plan-") as tmp:
        out = os.path.join(tmp, "load")
        emit = trace_emit_argv(arm, sched, paths, out, os.path.join(tmp, "scratch"))
        r = subprocess.run([sys.executable, *emit], capture_output=True, text=True, timeout=120, check=False)
        if r.returncode != 0:
            raise BakeoffError(f"load.py emit failed: {r.stderr.strip()}")
        lines = [f"  {shlex.join(['python3', *emit])}"]
        where = {}
        if arm == "C":
            where = place_jobs(out, sched["cluster"])
        with open(os.path.join(out, "launch.jsonl"), encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                at = f" on {where[rec['job']]}" if rec["job"] in where else ""
                lines.append(f"+{rec['arrival_s']:g}s {rec['job']} [{rec['class']}]{at}: {shlex.join(rec['argv'])}")
        return lines


def trace_emit_argv(arm: str, sched: dict, paths: dict, out: str, scratch: str) -> list:
    argv = [
        LOAD_PY,
        "emit",
        "--trace",
        sched["trace"],
        "--arm",
        "wrappers" if arm == "W" else "blut",
        "--out",
        out,
        "--scratch",
        scratch,
        "--time-scale",
        f"{sched['time_scale']:g}",
    ]
    if arm in ("B", "C"):
        argv += ["--blut", os.path.join(paths["bindir"], "blut")]
    if arm == "B" and "W" in sched["arms"]:
        # Against arm W, whose nodes each start through heavy, oneoff or
        # priority-build and so hold one of their slots, each node takes the
        # heavy-* pool slots the S5 shim would take for that wrapper, as arm B
        # of a jobs schedule does through the shim itself. A schedule without
        # arm W (participation, two nodes) keeps the trace's demand unthrottled,
        # as participation.py and cluster.py assume.
        argv.append("--wrapper-pools")
    return argv


# ---------------------------------------------------------------- cluster


def with_slices(text: str, slices: dict) -> str:
    """``text`` (a broker.toml) with its ``[queue.slices]`` table replaced by ``slices``.

    Each loopback node runs its work in slices of its own, so its own
    participation profile caps only its own work, as on a machine of its own.
    """
    body = [f"{cls} = {json.dumps(name)}" for cls, name in slices.items()]
    out, skipping, done = [], False, False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            skipping = False
            if stripped == "[queue.slices]":
                out += [line, *body]
                skipping = done = True
                continue
        if skipping and stripped and not stripped.startswith("#"):
            continue
        out.append(line)
    if not done:
        out += ["", "[queue.slices]", *body]
    return "\n".join(out) + "\n"


def node_slice(tag: str, index: int) -> str:
    """The parent slice of node ``index`` in run ``tag``; its classes' slices sit under it."""
    return f"blutbko{tag}n{index}"


def node_env(state: str, name: str) -> dict:
    env = {k: os.path.join(state, rel) for k, rel in STATE_ENV.items()}
    env["BLUT_NODE_ID"] = name
    return env


def cluster_setup(args) -> int:
    """Write each node's scratch state for one run of a two-node schedule.

    Node 1 (the submitter) uses ``--state``, as arm B always has; node k uses
    ``RUN_DIR/nodes/<name>/state``. Each gets broker.toml (the candidate, its
    own slices, then ``broker_extra``), and an ``env`` file of its state
    variables and ``BLUT_NODE_ID``. In arm C, node 1's broker.toml lists every
    other node under ``[hosts.<name>]``, reached through loopback-ssh.sh, which
    runs ``blut node-exec`` with that node's ``env`` (``RUN_DIR/loopback``).
    ``RUN_DIR/nodes.json`` records the nodes; run.sh reads the printed lines.
    """
    jobs = load_jobs(args.jobs)
    sched = load_schedule(args.schedule, jobs["jobs"])
    c = sched["cluster"]
    if c is None:
        raise BakeoffError(f"{args.schedule}: not a two-node schedule (no [cluster])")
    if not re.fullmatch(r"[A-Za-z0-9]+", args.tag):
        raise BakeoffError("--tag must be letters and digits (it names slices)")
    run_dir = os.path.abspath(args.run_dir)
    nodes = c["nodes"] if args.arm == "C" else c["nodes"][:1]
    with open(os.path.join(HERE, "broker.candidate.toml"), encoding="utf-8") as f:
        candidate = f.read()
    with open(sched["broker_extra"], encoding="utf-8") as f:
        extra = f.read()
    loopback = os.path.join(run_dir, "loopback")
    blut = os.path.abspath(args.blut)
    records = []
    for i, node in enumerate(nodes, 1):
        state = os.path.abspath(args.state) if i == 1 else os.path.join(run_dir, "nodes", node["name"], "state")
        os.makedirs(state, exist_ok=True)
        parent = node_slice(args.tag, i)
        text = with_slices(candidate, {"ci": f"{parent}-ci.slice", "batch": f"{parent}-batch.slice"})
        text += "\n" + extra
        if i == 1:
            for other in nodes[1:]:
                text += (
                    f"\n# Loopback node {other['name']} (bakeoff.py cluster-setup): loopback-ssh.sh runs\n"
                    f"# `blut node-exec` here with that node's own scratch state.\n"
                    f"[hosts.{other['name']}]\nssh = {json.dumps(other['name'])}\nblut_bin = {json.dumps(blut)}\n"
                )
        if tomllib is not None:
            tomllib.loads(text)
        with open(os.path.join(state, "broker.toml"), "w", encoding="utf-8") as f:
            f.write(text)
        env = node_env(state, node["name"])
        for name, path in env.items():
            if name in ("BLUT_BROKER_CONFIG", "BLUT_REGISTRY_DB", "BLUT_NODE_ID"):
                continue
            os.makedirs(path, exist_ok=True)
        env_lines = "".join(f"{k}={v}\n" for k, v in env.items())
        with open(os.path.join(state, "env"), "w", encoding="utf-8") as f:
            f.write(env_lines)
        if i > 1:
            os.makedirs(loopback, exist_ok=True)
            with open(os.path.join(loopback, node["name"] + ".env"), "w", encoding="utf-8") as f:
                f.write(env_lines)
        records.append({"name": node["name"], "profile": node["profile"], "state": state, "slice": parent + ".slice"})
    doc = {
        "schema": NODES_SCHEMA,
        "arm": args.arm,
        "placement": c["placement"] if args.arm == "C" else "local",
        "loopback": loopback if len(nodes) > 1 else None,
        "nodes": records,
    }
    with open(os.path.join(run_dir, "nodes.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
    print(f"cluster_n={len(records)}")
    for i, rec in enumerate(records, 1):
        for key in ("name", "profile", "state", "slice"):
            print(f"cluster_{key}_{i}={shlex.quote(rec[key])}")
    return 0


def read_nodes(run_dir: str):
    path = os.path.join(run_dir, "nodes.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if doc.get("schema") != NODES_SCHEMA:
        raise BakeoffError(f"{path}: schema {doc.get('schema')!r}, expected {NODES_SCHEMA}")
    return doc


def place_jobs(load_dir: str, cluster_cfg: dict) -> dict:
    """Give every plan node of arm C's job files its ``launch``; return job -> where.

    ``split``: the jobs in arrival order go to node 1, 2, ..., 1, 2, ...; a
    job for node 1 stays without ``launch`` (it runs here, as in arm B), and a
    job for another node is pinned there with ``launch = "ssh:<node>"``, so it
    waits for that node's own admission rather than run here. ``auto``: every
    plan node says ``launch = "auto"`` and blut decides (docs/GENERAL_RUNNER.md,
    Placement).
    """
    names = [n["name"] for n in cluster_cfg["nodes"]]
    launches = []
    with open(os.path.join(load_dir, "launch.jsonl"), encoding="utf-8") as f:
        for line in f:
            launches.append(json.loads(line))
    launches.sort(key=lambda r: (r["arrival_s"], r["job"]))
    where = {}
    for i, rec in enumerate(launches):
        if cluster_cfg["placement"] == "auto":
            launch, where[rec["job"]] = "auto", "auto"
        else:
            node = names[i % len(names)]
            launch, where[rec["job"]] = (None if node == names[0] else f"ssh:{node}"), node
        path = os.path.join(load_dir, rec["file"])
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
        if launch is not None:
            out = []
            for line in lines:
                out.append(line)
                if line.strip() == "[[node]]":
                    out.append(f"launch = {json.dumps(launch)}")
            lines = out
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    return where


def ran_on(jobs_dir: str, local: str) -> dict:
    """project -> the nodes its job's plan nodes ran on, from the submitter's job directories.

    A plan node placed on another host has a ``stage_placed`` event with
    ``target: "ssh"`` and the host's name; every other node ran here (``local``).
    """
    out = {}
    if not os.path.isdir(jobs_dir):
        return out
    for name in sorted(os.listdir(jobs_dir)):
        d = os.path.join(jobs_dir, name)
        try:
            with open(os.path.join(d, "launch.json"), encoding="utf-8") as f:
                project = ((json.load(f).get("ticket") or {}).get("project"))
            with open(os.path.join(d, "plan.json"), encoding="utf-8") as f:
                count = len(json.load(f).get("nodes") or [])
        except (OSError, ValueError):
            continue
        if not project:
            continue
        hosts = {}
        try:
            with open(os.path.join(d, "status.jsonl"), encoding="utf-8") as f:
                for line in f:
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        continue
                    if ev.get("kind") == "stage_placed" and ev.get("target") == "ssh" and ev.get("host"):
                        hosts[ev.get("node_idx")] = ev["host"]
        except OSError:
            pass
        where = set(hosts.values())
        if len(hosts) < count:
            where.add(local)
        if project in out:
            raise BakeoffError(f"{jobs_dir}: two jobs of project {project!r}; cannot tell which ran where")
        out[project] = sorted(where)
    return out


def cluster_snapshot(args) -> int:
    """Record in nodes.json the participation each node has in force now (``blut host show``)."""
    run_dir = os.path.abspath(args.run_dir)
    doc = read_nodes(run_dir)
    if doc is None:
        raise BakeoffError(f"{run_dir}: no nodes.json (run cluster-setup first)")
    for node in doc["nodes"]:
        env = dict(os.environ)
        env.update(node_env(node["state"], node["name"]))
        try:
            r = subprocess.run([args.blut, "host", "show", "--json"], env=env, capture_output=True, text=True, timeout=60, check=False)
            shown = json.loads(r.stdout).get("participation")
        except (OSError, ValueError, subprocess.TimeoutExpired) as e:
            shown = {"error": f"blut host show: {e}"}
        node["participation"] = shown
    with open(os.path.join(run_dir, "nodes.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
    return 0


# ---------------------------------------------------------------- prepare


def git(*argv, timeout=600) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *argv], capture_output=True, text=True, timeout=timeout, check=False)


def prepare(args) -> int:
    jobs = load_jobs(args.jobs)
    sched = load_schedule(args.schedule, jobs["jobs"])
    if sched["kind"] != "jobs":
        return 0
    os.makedirs(jobs["work_root"], exist_ok=True)
    done = set()
    for sub in sched["submits"]:
        job = jobs["jobs"][sub["job"]]
        if not sub["commit"]:
            continue
        key = (job["project"], sub["commit"])
        if key in done:
            continue
        done.add(key)
        dest = clone_dir(jobs["work_root"], job["project"], sub["commit"])
        if os.path.isdir(dest):
            head = git("-C", dest, "rev-parse", "HEAD").stdout.strip()
            dirty = git("-C", dest, "status", "--porcelain", "--untracked-files=no").stdout.strip()
            if head != sub["commit"] or dirty:
                raise BakeoffError(f"{dest}: not a clean checkout of {sub['commit']}; remove it and re-run")
            print(f"prepare: {dest} ok", file=sys.stderr)
            continue
        if args.dry_run:
            print(f"+ git clone --quiet --shared --no-checkout {job['source']} {dest}")
            print(f"+ git -C {dest} checkout --quiet --detach {sub['commit']}")
            continue
        for argv in (
            ("clone", "--quiet", "--shared", "--no-checkout", job["source"], dest),
            ("-C", dest, "checkout", "--quiet", "--detach", sub["commit"]),
        ):
            r = git(*argv)
            if r.returncode != 0:
                raise BakeoffError(f"git {' '.join(argv)}: {r.stderr.strip()}")
        print(f"prepare: {dest} at {sub['commit'][:12]}", file=sys.stderr)
    return 0


# ---------------------------------------------------------------- replay


BLUT_SHIM = """#!/usr/bin/env bash
# Generated by scripts/bakeoff/bakeoff.py for the bake-off's arm B; do not edit.
# The S5 heavy shim has no supersede or extra-needs flags, so this adds the
# submission's own (BAKEOFF_*) to `blut run` and runs the blut under test.
real={real}
if [ "${{1:-}}" = run ]; then
  shift
  extra=()
  if [ -n "${{BAKEOFF_SUPERSEDE_KEY:-}}" ]; then
    extra+=(--supersede "$BAKEOFF_SUPERSEDE_KEY" --supersede-ref "$BAKEOFF_SUPERSEDE_REF" --generation "$BAKEOFF_GENERATION")
  fi
  args=()
  while [ $# -gt 0 ]; do
    if [ "$1" = --needs ] && [ -n "${{BAKEOFF_NEEDS_EXTRA:-}}" ]; then
      args+=(--needs "$2,$BAKEOFF_NEEDS_EXTRA"); shift 2; continue
    fi
    if [ "$1" = -- ]; then break; fi
    args+=("$1"); shift
  done
  exec "$real" run "${{extra[@]}}" "${{args[@]}}" "$@"
fi
exec "$real" "$@"
"""


def install_bin(paths: dict, blut: str) -> None:
    """The B arm's PATH head: the S5 shims of this tree and the blut under test."""
    bindir = paths["bindir"]
    os.makedirs(bindir, exist_ok=True)
    heavy = os.path.join(SHIMS, "heavy")
    for prog in ("oneoff", "priority-build"):
        with open(os.path.join(SHIMS, prog), encoding="utf-8") as f:
            text = f.read()
        # The templates call the installed heavy by path; arm B calls the shim.
        text = text.replace('"$HOME/.local/bin/heavy"', shlex.quote(heavy))
        dest = os.path.join(bindir, prog)
        with open(dest, "w", encoding="utf-8") as f:
            f.write(text)
        os.chmod(dest, 0o755)
    link = os.path.join(bindir, "heavy")
    if os.path.lexists(link):
        os.unlink(link)
    os.symlink(heavy, link)
    dest = os.path.join(bindir, "blut")
    with open(dest, "w", encoding="utf-8") as f:
        f.write(BLUT_SHIM.format(real=shlex.quote(os.path.abspath(blut))))
    os.chmod(dest, 0o755)


def read_stamp(path: str) -> dict:
    """stamp.sh's file: start ms, the cgroup, the unit and its limits."""
    out = {"start_unix_ms": None, "cgroup": None, "unit": None, "limits": None}
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError:
        return out
    if not lines or not lines[0].strip().isdigit():
        return out
    out["start_unix_ms"] = int(lines[0].strip())
    limits = {}
    for line in lines[1:]:
        if line.startswith("cgroup="):
            out["cgroup"] = line[len("cgroup=") :]
        elif line.startswith("unit="):
            out["unit"] = line[len("unit=") :] or None
        elif "=" in line:
            k, v = line.split("=", 1)
            if k in LIMIT_PROPS:
                limits[k] = v
    out["limits"] = limits or None
    return out


CARGO_RE = re.compile(r"test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored")
NEXTEST_RE = re.compile(r"Summary \[[^\]]*\]\s+(\d+) tests? run: (\d+) passed(.*)")
PYTEST_RE = re.compile(r"\b(\d+) (passed|failed|skipped)\b")


def test_counts(text: str):
    """Sums of passed, failed and ignored tests over cargo, nextest and pytest summaries; None if none."""
    counts = {"passed": 0, "failed": 0, "ignored": 0}
    found = False
    for m in CARGO_RE.finditer(text):
        found = True
        counts["passed"] += int(m.group(1))
        counts["failed"] += int(m.group(2))
        counts["ignored"] += int(m.group(3))
    for m in NEXTEST_RE.finditer(text):
        found = True
        counts["passed"] += int(m.group(2))
        rest = m.group(3)
        f = re.search(r"(\d+) failed", rest)
        s = re.search(r"(\d+) skipped", rest)
        counts["failed"] += int(f.group(1)) if f else 0
        counts["ignored"] += int(s.group(1)) if s else 0
    for line in text.splitlines():
        # pytest's last line: "3 passed, 1 skipped in 0.12s", with or without ===.
        if re.search(r"\bin \d+(\.\d+)?s\b", line) and PYTEST_RE.search(line) and "test result" not in line:
            found = True
            for n, what in PYTEST_RE.findall(line):
                counts[{"passed": "passed", "failed": "failed", "skipped": "ignored"}[what]] += int(n)
    return counts if found else None


def signal_group(proc, sig) -> None:
    try:
        os.killpg(proc.pid, sig)
    except OSError:
        pass


def replay(args) -> int:
    jobs = load_jobs(args.jobs)
    sched = load_schedule(args.schedule, jobs["jobs"])
    run_dir = os.path.abspath(args.run_dir)
    paths = run_paths(args.state or os.path.join(run_dir, "state"), run_dir, args.wrappers_dir)
    paths["work_root"] = jobs["work_root"]
    paths["path"] = os.environ.get("PATH", "/usr/bin:/bin")
    if args.arm == "C" and sched["cluster"] is None:
        raise BakeoffError(f"{args.schedule}: arm C runs a two-node schedule ([cluster])")
    if args.arm in ("B", "C"):
        if not args.blut:
            raise BakeoffError(f"arm {args.arm} needs --blut, the blut binary under test")
        install_bin(paths, args.blut)
        for name, rel in STATE_ENV.items():
            target = os.path.join(paths["state"], rel)
            is_file = name in ("BLUT_BROKER_CONFIG", "BLUT_REGISTRY_DB")
            os.makedirs(os.path.dirname(target) if is_file else target, exist_ok=True)
        if not os.path.isfile(os.path.join(paths["state"], "broker.toml")):
            raise BakeoffError(f"{paths['state']}/broker.toml is missing: arm B would fall back to the flock body")
    if sched["kind"] == "trace":
        return replay_trace(args, sched, paths, run_dir)
    os.makedirs(paths["records"], exist_ok=True)
    os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
    for sub in sched["submits"]:
        if sub["commit"]:
            cwd = clone_dir(jobs["work_root"], jobs["jobs"][sub["job"]]["project"], sub["commit"])
            if not os.path.isdir(cwd):
                raise BakeoffError(f"{cwd} is missing: run prepare first")
    stop = {"now": False}

    def on_term(_sig, _frame):
        stop["now"] = True

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    pending = list(sched["submits"])
    running = {}
    records = []
    t0 = time.monotonic()
    deadline = t0 + sched["window_s"]
    out = open(os.path.join(run_dir, "jobs.jsonl"), "w", encoding="utf-8")

    def finish(sub, proc, started_ms, status, usage, timed_out=False):
        job = jobs["jobs"][sub["job"]]
        log_path = os.path.join(run_dir, "logs", sub["id"] + ".log")
        try:
            with open(log_path, encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError:
            text = ""
        stamp = read_stamp(os.path.join(paths["records"], sub["id"] + ".stamp"))
        rec = {
            "schema": JOB_RECORD_SCHEMA,
            "kind": "jobs",
            "arm": args.arm,
            "sub": sub["id"],
            "job": sub["job"],
            "project": job["project"],
            "class": job["class"],
            "commit": sub["commit"],
            "generation": sub["generation"],
            "victim_of": sub["victim_of"],
            "expect": job["expect"],
            "submit_unix_ms": started_ms,
            "start_unix_ms": stamp["start_unix_ms"],
            "end_unix_ms": int(time.time() * 1000),
            "exit": os.waitstatus_to_exitcode(status) if status is not None else None,
            "timed_out": timed_out,
            "tests": test_counts(text),
            "unit": stamp["unit"],
            "cgroup": stamp["cgroup"],
            "limits": stamp["limits"],
            "driver_cpu_s": round(usage.ru_utime + usage.ru_stime, 3) if usage is not None else None,
        }
        records.append(rec)
        out.write(json.dumps(rec, sort_keys=True) + "\n")
        out.flush()

    try:
        while (pending or running) and not stop["now"] and time.monotonic() < deadline:
            now = time.monotonic() - t0
            while pending and pending[0]["at"] <= now:
                sub = pending.pop(0)
                job = jobs["jobs"][sub["job"]]
                cwd, env, argv = command(args.arm, sub, job, paths)
                os.makedirs(cwd, exist_ok=True)
                full_env = dict(os.environ)
                full_env.update(env)
                log = open(os.path.join(run_dir, "logs", sub["id"] + ".log"), "w", encoding="utf-8")
                # Submitted before the child exists, so its stamp can never precede it.
                submitted_ms = int(time.time() * 1000)
                # Its own process group, so a stop reaches the wrapper and what it started
                # in its scope (heavy's legacy body does not exec the command).
                proc = subprocess.Popen(
                    argv, cwd=cwd, env=full_env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                )
                log.close()
                running[sub["id"]] = (sub, proc, submitted_ms)
                print(f"replay: +{now:.0f}s {sub['id']} ({sub['job']}) started", file=sys.stderr)
            for sid, (sub, proc, started) in list(running.items()):
                pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
                if pid:
                    proc.returncode = os.waitstatus_to_exitcode(status)
                    finish(sub, proc, started, status, usage)
                    del running[sid]
            time.sleep(0.2)
        timed_out = bool(pending or running) and not stop["now"]
        if running:
            for _sub, proc, _ in running.values():
                signal_group(proc, signal.SIGTERM)
            grace = time.monotonic() + args.grace
            for sid, (sub, proc, started) in list(running.items()):
                status = usage = None
                while time.monotonic() < grace:
                    pid, st, us = os.wait4(proc.pid, os.WNOHANG)
                    if pid:
                        status, usage = st, us
                        break
                    time.sleep(0.2)
                if status is None:
                    signal_group(proc, signal.SIGKILL)
                    _, status, usage = os.wait4(proc.pid, 0)
                finish(sub, proc, started, status, usage, timed_out=True)
        for sub in pending:
            job = jobs["jobs"][sub["job"]]
            records.append(None)
            out.write(
                json.dumps(
                    {
                        "schema": JOB_RECORD_SCHEMA,
                        "arm": args.arm,
                        "sub": sub["id"],
                        "job": sub["job"],
                        "project": job["project"],
                        "never_submitted": True,
                        "timed_out": True,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
    finally:
        out.close()
    if stop["now"] or timed_out:
        print("replay: stopped before every job ended; the run is incomplete", file=sys.stderr)
        return 2
    return 0 if all(r and r["exit"] == 0 for r in records) else 1


def launch_pools(load_dir: str) -> set:
    """The pools the emitted ``blut run`` lines take a slot of (``--pool NAME``)."""
    names = set()
    with open(os.path.join(load_dir, "launch.jsonl"), encoding="utf-8") as f:
        for line in f:
            argv = json.loads(line)["argv"]
            names.update(argv[i + 1] for i, a in enumerate(argv[:-1]) if a == "--pool")
    return names


def check_pools(load_dir: str, broker_path: str) -> None:
    """Refuse a replay whose jobs name a pool the run's broker.toml does not define."""
    named = launch_pools(load_dir)
    if not named:
        return
    missing = sorted(named - set(read_toml(broker_path).get("pools") or {}))
    if missing:
        raise BakeoffError(
            f"{broker_path} defines no pool {', '.join(missing)}: arm B would not hold the wrappers' slots"
        )


def replay_trace(args, sched: dict, paths: dict, run_dir: str) -> int:
    """The synthetic trace through load.py; its results become job records."""
    load_dir = os.path.join(run_dir, "load")
    env = dict(os.environ)
    nodes = None
    if sched["cluster"] is not None:
        nodes = read_nodes(run_dir)
        if nodes is None or nodes.get("arm") != args.arm:
            raise BakeoffError(f"{run_dir}: no nodes.json for arm {args.arm} (run cluster-setup first)")
    if args.arm in ("B", "C"):
        env["PATH"] = f"{paths['bindir']}:{env.get('PATH', '')}"
        for name, rel in STATE_ENV.items():
            env[name] = os.path.join(paths["state"], rel)
    else:
        env["BLUT_RESP_WRAPPERS"] = paths["wrappers_dir"]
    if nodes is not None:
        env["BLUT_NODE_ID"] = nodes["nodes"][0]["name"]
        if nodes.get("loopback"):
            env["BLUT_SSH_PROGRAM"] = os.path.join(HERE, "loopback-ssh.sh")
            env["BLUT_BAKEOFF_LOOPBACK"] = nodes["loopback"]
    emit = trace_emit_argv(args.arm, sched, paths, load_dir, os.path.join(paths["scratch"], "trace"))
    r = subprocess.run([sys.executable, *emit], env=env, timeout=300, check=False)
    if r.returncode != 0:
        raise BakeoffError("load.py emit failed")
    if args.arm in ("B", "C"):
        check_pools(load_dir, os.path.join(paths["state"], "broker.toml"))
    assigned = {}
    if args.arm == "C":
        assigned = place_jobs(load_dir, sched["cluster"])
    try:
        rc = subprocess.run(
            [sys.executable, LOAD_PY, "replay", "--dir", load_dir], env=env, timeout=sched["window_s"], check=False
        ).returncode
    except subprocess.TimeoutExpired:
        rc = 2
    launches = {}
    with open(os.path.join(load_dir, "launch.jsonl"), encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            launches[rec["job"]] = rec
    results = {}
    path = os.path.join(load_dir, "results.jsonl")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                results[rec["job"]] = rec
    placed = {}
    if nodes is not None:
        placed = ran_on(env["LAMU_TRAIN_JOBS_DIR"], nodes["nodes"][0]["name"])
    with open(os.path.join(run_dir, "jobs.jsonl"), "w", encoding="utf-8") as out:
        for job, launch in sorted(launches.items()):
            res = results.get(job)
            out.write(
                json.dumps(
                    {
                        "schema": JOB_RECORD_SCHEMA,
                        "kind": "trace",
                        "arm": args.arm,
                        "sub": job,
                        "job": job,
                        "project": launch["project"],
                        "class": launch["class"],
                        "commit": None,
                        "generation": None,
                        "victim_of": None,
                        "expect": "same",
                        "submit_unix_ms": res["submit_unix_ms"] if res else None,
                        "start_unix_ms": None,
                        "end_unix_ms": res["end_unix_ms"] if res else None,
                        "exit": res["exit"] if res else None,
                        "timed_out": res is None,
                        "tests": None,
                        "unit": None,
                        "cgroup": None,
                        "limits": None,
                        "driver_cpu_s": None,
                        # A two-node schedule: where the job was meant to run
                        # (arm C's split; "auto"; None otherwise) and the
                        # nodes its plan nodes ran on.
                        "assigned": assigned.get(job),
                        "ran_on": placed.get(launch["project"]) if nodes is not None else None,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
    if rc == 130 or rc == 2 or len(results) < len(launches):
        return 2
    return rc


# ---------------------------------------------------------------- wlat


def wlat(args) -> int:
    os.makedirs(args.dir, exist_ok=True)
    stop = {"now": False}

    def on_term(_sig, _frame):
        stop["now"] = True

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    path = os.path.join(args.dir, f"wlat-{os.getpid()}")
    block = os.urandom(4096)
    out = open(args.out, "a", encoding="utf-8")
    try:
        while not stop["now"]:
            t = time.time()
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.write(fd, block)
                os.fdatasync(fd)
            finally:
                os.close(fd)
            ms = (time.time() - t) * 1000
            out.write(json.dumps({"schema": WLAT_SCHEMA, "t_unix_ms": int(t * 1000), "ms": round(ms, 3)}) + "\n")
            out.flush()
            end = time.monotonic() + args.every
            while not stop["now"] and time.monotonic() < end:
                time.sleep(0.1)
    finally:
        out.close()
        try:
            os.unlink(path)
        except OSError:
            pass
    return 0


# ---------------------------------------------------------------- metrics


def jsonl(path: str, schema: str) -> list:
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    raise BakeoffError(f"{path}:{i}: not JSON (truncated?)") from None
                if rec.get("schema") != schema:
                    raise BakeoffError(f"{path}:{i}: schema {rec.get('schema')!r}, expected {schema}")
                out.append(rec)
    except OSError as e:
        raise BakeoffError(f"{path}: unreadable: {e}") from None
    return out


def pct(values: list, q: float):
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


def planted_oom_kills(samples: list, jobs: list) -> tuple:
    """The OOM kills the kernel made in the planted hogs' units, and how
    each was placed: ``(count, [placement, ...])``.

    /proc/vmstat ``oom_kill`` counts processes, and a unit with
    ``OOMPolicy=kill`` loses all of them to one OOM (the ci4s run of
    2026-12-31: 5 per hog, where the unit reported one OOM kill). The hog's
    unit is gone before the next sample, so its own count cannot be read.
    Between two samples where the counter moved and a hog that died lived,
    the kills of the hog's slice (its ``memory.events``, which keeps a removed
    child's count) are the hog's less those of every other unit of that slice
    (``unit_oom_kills``). They stay unplaced, and so outside the jobs, when
    the slice was not sampled, when another unit of the slice ended in that
    interval or a job of the run ran there unseen, or, for samples without
    unit counts, when any other job of the run shared the slice then. A kill
    is placed at most once, and never more than the system counter moved.
    """
    hogs = [
        r
        for r in jobs
        if r.get("expect") == "oom_under_blut"
        and r.get("exit") not in (0, None)
        and r.get("cgroup")
        and r.get("start_unix_ms") is not None
        and r.get("end_unix_ms") is not None
    ]
    if not hogs:
        return 0, []

    def slice_of(rec):
        return os.path.basename(os.path.dirname(rec["cgroup"].rstrip("/")))

    def unit_of(rec):
        return os.path.basename(rec["cgroup"].rstrip("/"))

    def kills(s, name):
        return (((s.get("cgroups") or {}).get(name) or {}).get("memory_events") or {}).get("oom_kill")

    def units(s, name):
        return ((s.get("cgroups") or {}).get(name) or {}).get("unit_oom_kills")

    def overlaps(rec, t0, t1):
        start = rec.get("start_unix_ms", rec.get("submit_unix_ms"))
        end = rec.get("end_unix_ms")
        return start is not None and start < t1 and (end is None or end > t0)

    placed = 0
    notes = []
    for a, b in zip(samples, samples[1:]):
        va, vb = (a.get("vmstat") or {}).get("oom_kill"), (b.get("vmstat") or {}).get("oom_kill")
        if va is None or vb is None or vb <= va:
            continue
        left = vb - va
        t0, t1 = a["t_unix_ms"], b["t_unix_ms"]
        for hog in hogs:
            if left <= 0 or not overlaps(hog, t0, t1):
                continue
            name, mine = slice_of(hog), unit_of(hog)
            note = {"t0_unix_ms": t0, "t1_unix_ms": t1, "sub": hog.get("sub"), "slice": name, "placed": 0}
            notes.append(note)
            ka, kb = kills(a, name), kills(b, name)
            if ka is None or kb is None:
                note["why"] = "the hog's slice was not sampled"
                continue
            moved = kb - ka
            if moved <= 0:
                note["why"] = "no kill in the hog's slice"
                continue
            others = [r for r in jobs if r is not hog and r.get("cgroup") and slice_of(r) == name and overlaps(r, t0, t1)]
            ua, ub = units(a, name), units(b, name)
            if ua is None or ub is None:
                if others:
                    note["why"] = f"{len(others)} other job(s) shared the slice and the samples name no units"
                    continue
                theirs = 0
            else:
                if any(v is None for k, v in {**ua, **ub}.items() if k != mine):
                    note["why"] = "a unit's count was unreadable"
                    continue
                gone = sorted(set(ua) - set(ub) - {mine})
                if gone:
                    note["why"] = f"unit(s) {gone} ended in the interval"
                    continue
                unseen = sorted(unit_of(r) for r in others if unit_of(r) not in ua and unit_of(r) not in ub)
                if unseen:
                    note["why"] = f"job unit(s) {unseen} ran unseen"
                    continue
                theirs = sum(max(0, ub[k] - ua.get(k, 0)) for k in ub if k != mine)
            take = max(0, min(left, moved - theirs))
            note["placed"] = take
            placed += take
            left -= take
    return placed, notes


def metrics(args) -> int:
    run = os.path.abspath(args.run)
    phase = None
    for rec in jsonl(os.path.join(run, "phases.jsonl"), "blut.resp-phase/v1"):
        if rec["phase"] == args.phase:
            phase = rec
    if phase is None:
        raise BakeoffError(f"{run}: no phase {args.phase} in phases.jsonl")
    lo, hi = phase["start_unix_ms"], phase["end_unix_ms"]
    samples = [s for s in jsonl(os.path.join(run, "samples.jsonl"), "blut.resp-sample/v1") if lo <= s["t_unix_ms"] <= hi]
    if len(samples) < 2:
        raise BakeoffError(f"{run}: fewer than 2 samples in phase {args.phase}")

    def vm(s, key):
        return (s.get("vmstat") or {}).get(key)

    def delta(key):
        a, b = vm(samples[0], key), vm(samples[-1], key)
        return None if a is None or b is None else b - a

    def peak(cg, res, kind):
        vals = []
        for s in samples:
            psi = ((s.get("cgroups") or {}).get(cg) or {}).get("psi") or {}
            v = ((psi.get(res) or {}).get(kind) or {}).get("avg10")
            if v is not None:
                vals.append(v)
        return max(vals) if vals else None

    def swap_used_peak_kb():
        vals = []
        for s in samples:
            mi = s.get("meminfo") or {}
            # sample.py's parse_meminfo writes kB values under `<Field>_kb`.
            if "SwapTotal_kb" in mi and "SwapFree_kb" in mi:
                vals.append(mi["SwapTotal_kb"] - mi["SwapFree_kb"])
        return max(vals) if vals else None

    jobs_path = os.path.join(run, "jobs.jsonl")
    jobs = jsonl(jobs_path, JOB_RECORD_SCHEMA) if os.path.exists(jobs_path) else []
    planted, placements = planted_oom_kills(samples, jobs)

    wl = []
    wpath = os.path.join(run, "wlat.jsonl")
    if os.path.exists(wpath):
        wl = [w["ms"] for w in jsonl(wpath, WLAT_SCHEMA) if lo <= w["t_unix_ms"] <= hi]
    out = {
        "schema": METRICS_SCHEMA,
        "phase": args.phase,
        "samples": len(samples),
        "oom_kill_delta": delta("oom_kill"),
        # The kills of oom_kill_delta the kernel made in the planted hogs'
        # units (planted_oom_kills); verdict.py's oom_outside_jobs is the rest.
        "oom_kill_planted": planted,
        "oom_kill_placements": placements,
        "pswpout_delta": delta("pswpout"),
        "swap_used_peak_kb": swap_used_peak_kb(),
        "session_memory_full_avg10_peak": peak("session.slice", "memory", "full"),
        "probe_memory_full_avg10_peak": peak("probe", "memory", "full"),
        "wlat_probes": len(wl),
        "wlat_p99_ms": pct(wl, 0.99),
    }
    with open(os.path.join(run, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    return 0


# ---------------------------------------------------------------- main


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(q):
        q.add_argument("--jobs", default=os.path.join(HERE, "jobs.toml"))
        q.add_argument("--schedule", required=True)
        q.add_argument("--wrappers-dir", default="~/.local/bin", help="arm W's installed wrappers")

    q = sub.add_parser("plan", help="print both arms' commands")
    common(q)
    q.add_argument("--arm", choices=(*ARMS, "both"), default="both")
    q.add_argument("--work", default="/tmp/blut-bakeoff", help="where run.sh puts a run's directory (rN-<arm>)")
    q = sub.add_parser("prepare", help="make the shared clones")
    common(q)
    q.add_argument("--dry-run", action="store_true")
    q = sub.add_parser("replay", help="replay a schedule through one arm")
    common(q)
    q.add_argument("--arm", choices=ARMS, required=True)
    q.add_argument("--run-dir", required=True)
    q.add_argument("--state", help="arm B's blut state and bin directory (default RUN_DIR/state)")
    q.add_argument("--blut", help="arm B: the blut binary under test")
    q.add_argument("--grace", type=float, default=60.0)
    q = sub.add_parser("wlat", help="write-latency probe")
    q.add_argument("--dir", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--every", type=float, default=2.0)
    q = sub.add_parser("info", help="a schedule's run-level settings, as shell assignments")
    common(q)
    q = sub.add_parser("metrics", help="fold a run's samples into metrics.json")
    q.add_argument("--run", required=True)
    q.add_argument("--phase", default="L")
    q = sub.add_parser("cluster-setup", help="a two-node schedule: write each node's scratch state")
    common(q)
    q.add_argument("--arm", choices=("B", "C"), required=True)
    q.add_argument("--run-dir", required=True)
    q.add_argument("--state", required=True, help="node 1's state directory (the submitter's)")
    q.add_argument("--blut", required=True, help="the blut under test (every node runs it)")
    q.add_argument("--tag", required=True, help="letters and digits naming this run's slices")
    q = sub.add_parser("cluster-snapshot", help="record each node's participation in force in nodes.json")
    q.add_argument("--run-dir", required=True)
    q.add_argument("--blut", required=True)
    args = p.parse_args(argv)
    try:
        return {
            "plan": plan,
            "prepare": prepare,
            "replay": replay,
            "wlat": wlat,
            "metrics": metrics,
            "info": info,
            "cluster-setup": cluster_setup,
            "cluster-snapshot": cluster_snapshot,
        }[args.cmd](args)
    except BakeoffError as err:
        print(f"bakeoff: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
