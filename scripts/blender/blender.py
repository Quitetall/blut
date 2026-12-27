#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The blender: an adversarial robustness suite for the host queue
(docs/BLENDER.md, S7-blender).

Every scenario drives a blut binary built from this tree against scratch
state only (a sandbox under $TMPDIR), states the invariant it checks, and
passes or fails on its own. A scenario is two halves:

- ``drive(sb)`` runs blut and returns observations (plain data);
- ``check(obs)`` turns observations into named checks, each true or false.

``check`` never touches the host, so tools/test_blender.py can feed it planted
defects and prove that every check can fail.

Tiers: ``ci`` scenarios need no systemd (containment off, systemctl replaced
by a shim) and run in GitHub CI; ``host`` scenarios start real transient user
units (named ``blut-cmd-blender-*``, stopped by name) and run only on a host,
with --tier host or --tier all.

Usage: blender.py --list | [--tier ci|host|all] [--out DIR] [NAME...]
Exit: 0 every selected scenario passed (or was skipped), 1 a scenario failed,
2 usage.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

RECORD_SCHEMA = "blut.blender/v1"
SUMMARY_SCHEMA = "blut.blender.summary/v1"
BOOT = "blender-boot"
HERE = Path(__file__).resolve().parent
SHIMS = HERE / "shims"

# The broker every scenario starts from: a fixed capacity, so admission does
# not depend on the machine, and no box-wide GPU lock. cpu admission is on
# (off by default since 2026-12-19) and ram admission too (on by default
# since 2026-12-26): the contention and order checks need capacity holds to
# create waiting tickets. default_ram = 0 bills a node only the ram= it
# declares, as the scenarios were written for (P14 bills 2G by default).
BASE_BROKER = """\
[queue]
legacy_gpu_lock = false

[queue.capacity]
cpu = 4
ram = "8G"
gpu = 0

[queue.admission]
cpu = true
ram = true
default_ram = 0

[pools.lic]
slots = 2
"""


# ── Checks and records ───────────────────────────────────────────────────


# Checks that fail today because of a filed engine defect: (scenario, check
# name) -> issue. Such a failure is reported as `known` and does not fail the
# run; once the defect is fixed the check passes and the entry must go
# (tools/test_blender.py fails on a known defect that no longer reproduces).
KNOWN_DEFECTS: dict[tuple[str, str], str] = {}


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""
    known: str = ""

    def to_json(self) -> dict:
        out = {"name": self.name, "ok": bool(self.ok)}
        if self.detail:
            out["detail"] = self.detail
        if self.known:
            out["known"] = self.known
        return out


def check(name: str, ok: bool, detail: str = "") -> Check:
    return Check(name, bool(ok), detail)


@dataclass
class Scenario:
    name: str
    tier: str  # "ci" or "host"
    invariant: str
    drive: Callable[["Sandbox"], dict]
    check: Callable[[dict], list]
    needs: tuple = ()  # programs the drive needs on PATH


SCENARIOS: dict[str, Scenario] = {}


def scenario(name: str, tier: str, invariant: str, check_fn, needs=()):
    """Register ``drive`` as scenario ``name``."""

    def wrap(drive):
        SCENARIOS[name] = Scenario(name, tier, invariant, drive, check_fn, tuple(needs))
        return drive

    return wrap


def record(sc: Scenario, status: str, checks: list, metrics: dict, secs: float, note: str = "") -> dict:
    out = {
        "schema": RECORD_SCHEMA,
        "scenario": sc.name,
        "tier": sc.tier,
        "invariant": sc.invariant,
        "status": status,
        "checks": [c.to_json() for c in checks],
        "metrics": metrics,
        "duration_s": round(secs, 3),
    }
    if note:
        out["note"] = note
    return out


# Filed defects that are races: their check fails only when the race is
# hit, so a pass does not mean the defect is gone. A failure reads `known`.
RACY_DEFECTS: dict[tuple[str, str], str] = {}


def mark_known(scenario_name: str, checks: list) -> list:
    for c in checks:
        if not c.ok:
            key = (scenario_name, c.name)
            c.known = KNOWN_DEFECTS.get(key) or RACY_DEFECTS.get(key, "")
    return checks


def verdict(checks: list) -> str:
    """pass; known (only filed defects failed); fail; error (no checks)."""
    if not checks:
        return "error"
    if all(c.ok for c in checks):
        return "pass"
    return "known" if all(c.ok or c.known for c in checks) else "fail"


# ── The sandbox ───────────────────────────────────────────────────────────


class Sandbox:
    """One scenario's state directories, environment and child processes.

    Every state path blut reads is pinned under ``root``; HOME too, so a
    stray default never reaches the owner's ~/.config or ~/.local/state.
    """

    STATE = [
        ("HOME", "home"),
        ("BLUT_ADMISSION_DIR", "admission"),
        ("BLUT_BROKER_CONFIG", "broker.toml"),
        ("BLUT_REGISTRY_DB", "registry.db"),
        ("BLUT_EXP_STATE_DIR", "exp-state"),
        ("BLUT_EXP_DIR", "exp"),
        ("LAMU_TRAIN_JOBS_DIR", "jobs"),
        ("LAMU_TRAIN_DATA_DIR", "data"),
        ("LAMU_TRAIN_CACHE_DIR", "global-cache"),
        ("XDG_DATA_HOME", "xdg-data"),
        ("XDG_CACHE_HOME", "xdg-cache"),
        ("XDG_CONFIG_HOME", "xdg-config"),
        ("XDG_STATE_HOME", "xdg-state"),
        ("BLUT_SHIM_DIR", "shim"),
    ]

    def __init__(self, blut: str, root: Path, tier: str = "ci", broker: str = BASE_BROKER):
        self.blut = blut
        self.root = root
        self.tier = tier
        self.children: list[subprocess.Popen] = []
        self.units: list[str] = []
        for sub in ["home", "work", "jobs", "admission", "shim", "logs"]:
            (root / sub).mkdir(parents=True, exist_ok=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("BLUT_", "LAMU_", "XDG_"))}
        for key, sub in self.STATE:
            env[key] = str(root / sub)
        env["BLUT_BOOT_ID"] = BOOT
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["BLUT_SYSTEMD_RUN"] = str(root / "no-systemd-run")
        if tier == "ci":
            env["BLUT_NO_CONTAIN"] = "1"
            env["BLUT_SYSTEMCTL"] = str(SHIMS / "systemctl")
            env["XDG_RUNTIME_DIR"] = str(root / "xdg-runtime")
            (root / "xdg-runtime").mkdir(exist_ok=True)
        else:
            # Real systemd: units start in the owner's user manager, so the
            # runtime dir (and its bus) must be the real one.
            env.pop("BLUT_SYSTEMD_RUN")
        self.env = env
        self.write_broker(broker)

    # paths
    @property
    def admission(self) -> Path:
        return self.root / "admission"

    @property
    def jobs_dir(self) -> Path:
        return self.root / "jobs"

    @property
    def work(self) -> Path:
        return self.root / "work"

    def write_broker(self, body: str) -> None:
        (self.root / "broker.toml").write_text(body)

    def set_readings(self, readings: dict | None) -> None:
        path = self.root / "readings.json"
        if readings is None:
            self.env.pop("BLUT_ADMISSION_READINGS", None)
            return
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(readings))
        tmp.replace(path)
        self.env["BLUT_ADMISSION_READINGS"] = str(path)

    # running blut
    def blut_run(self, *args: str, timeout: float = 60, env: dict | None = None) -> subprocess.CompletedProcess:
        full_env = dict(self.env, **(env or {}))
        return subprocess.run(
            [self.blut, *args],
            env=full_env,
            cwd=self.work,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def hold_script(self, name: str, secs: int = 300) -> str:
        """touch <work>/<name>.started, then wait until <name>.release or
        all.release exists (at most ``secs``)."""
        w = self.work
        return (
            f"touch '{w}/{name}.started'; i=0; "
            f"while [ $i -lt {secs * 10} ] && [ ! -e '{w}/{name}.release' ] "
            f"&& [ ! -e '{w}/all.release' ]; do sleep 0.1; i=$((i+1)); done; "
            f"touch '{w}/{name}.done'"
        )

    def launch(self, name: str, *flags: str, script: str | None = None, env: dict | None = None) -> subprocess.Popen:
        """``blut run FILE FLAGS`` in the background, FILE a one-node DAG whose
        node ``blender-<name>`` runs ``script`` with /bin/sh (its unit, on the
        host tier, is ``blut-cmd-blender-<name>-*``). Output goes to
        logs/<name>.log."""
        script = script if script is not None else self.hold_script(name)
        dag = self.work / f"{name}.toml"
        dag.write_text(f'version = 1\n\n[[node]]\nid = "blender-{name}"\nsh = {json.dumps(script)}\n')
        log = open(self.root / "logs" / f"{name}.log", "w")
        argv = [self.blut, "run", str(dag), *flags]
        child = subprocess.Popen(
            argv,
            env=dict(self.env, **(env or {})),
            cwd=self.work,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        log.close()
        self.children.append(child)
        return child

    def log(self, name: str) -> str:
        try:
            return (self.root / "logs" / f"{name}.log").read_text(errors="replace")
        except OSError:
            return ""

    def started(self, name: str) -> bool:
        return (self.work / f"{name}.started").exists()

    def release(self, name: str = "all") -> None:
        (self.work / f"{name}.release").write_text("")

    # waiting
    @staticmethod
    def wait_for(pred: Callable[[], bool], within: float, every: float = 0.05) -> bool:
        deadline = time.monotonic() + within
        while True:
            if pred():
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(every)

    def wait_exit(self, child: subprocess.Popen, within: float) -> int | None:
        try:
            return child.wait(timeout=within)
        except subprocess.TimeoutExpired:
            return None

    # the ledger, read the way a careful operator would
    def entries(self, sub: str) -> list[dict]:
        """Every ``*.json`` under admission/<sub> (not dot files), parsed;
        an unparseable one is returned as {"_unparseable": path}."""
        out = []
        d = self.admission / sub
        if not d.is_dir():
            return out
        for p in sorted(d.iterdir()):
            if p.suffix != ".json" or p.name.startswith("."):
                continue
            try:
                out.append(json.loads(p.read_text()))
            except (OSError, ValueError):
                out.append({"_unparseable": str(p)})
        return out

    def events(self) -> tuple[list[dict], list[str]]:
        """(parsed events.jsonl records, lines that do not parse)."""
        path = self.admission / "events.jsonl"
        good, bad = [], []
        try:
            text = path.read_text(errors="replace")
        except OSError:
            return good, bad
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                good.append(json.loads(line))
            except ValueError:
                bad.append(line[:200])
        return good, bad

    def job_ids(self) -> list[str]:
        if not self.jobs_dir.is_dir():
            return []
        return sorted(p.name for p in self.jobs_dir.iterdir() if p.is_dir())

    def job_state(self, job: str) -> str | None:
        try:
            return (self.jobs_dir / job / "state").read_text().strip()
        except OSError:
            return None

    def queue_status(self) -> dict | None:
        out = self.blut_run("queue", "status", "--json", timeout=60)
        if out.returncode != 0:
            return None
        try:
            return json.loads(out.stdout)
        except ValueError:
            return None

    # cleanup
    def close(self) -> None:
        self.release("all")
        for child in self.children:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except OSError:
                    pass
        for child in self.children:
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except OSError:
                    pass
                child.wait(timeout=10)
        for unit in self.units:
            subprocess.run(["systemctl", "--user", "stop", unit], capture_output=True, timeout=30)


def blender_units() -> list[str]:
    """Live transient user units the blender started (``blut-cmd-blender-*``)."""
    try:
        out = subprocess.run(
            ["systemctl", "--user", "list-units", "--all", "--plain", "--no-legend", "blut-cmd-blender-*"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    units = []
    for line in out.stdout.splitlines():
        parts = line.split()
        if parts and parts[0].startswith("blut-cmd-blender-") and "active" in parts[2:4]:
            units.append(parts[0])
    return units


def stop_blender_units() -> None:
    """Stop the blender's units by name, and the freezer self-test's slice
    (``blut-blender.slice``, set in the pause scenario's broker.toml)."""
    for unit in blender_units() + ["blut-blender.slice"]:
        subprocess.run(["systemctl", "--user", "stop", unit], capture_output=True, timeout=30)


# ── Running ──────────────────────────────────────────────────────────────


def find_blut() -> str | None:
    """$BLUT_BIN, else the engine CLI example this tree builds
    (``cargo build --example blut_cli``), debug before release."""
    env = os.environ.get("BLUT_BIN")
    if env:
        return env
    repo = HERE.parent.parent
    for profile in ("debug", "release"):
        cand = repo / "target" / profile / "examples" / "blut_cli"
        if cand.is_file():
            return str(cand)
    return None


def selected(names: list[str], tier: str) -> list[Scenario]:
    if names:
        unknown = [n for n in names if n not in SCENARIOS]
        if unknown:
            raise SystemExit(f"blender: unknown scenario(s): {', '.join(unknown)} (see --list)")
        return [SCENARIOS[n] for n in names]
    return [s for s in SCENARIOS.values() if tier == "all" or s.tier == tier]


def run_one(sc: Scenario, blut: str, scratch: Path) -> dict:
    missing = [p for p in sc.needs if shutil.which(p) is None]
    if missing:
        return record(sc, "skip", [], {}, 0.0, f"needs {', '.join(missing)} on PATH")
    root = Path(tempfile.mkdtemp(prefix=f"{sc.name}-", dir=scratch))
    sb = Sandbox(blut, root, sc.tier)
    started = time.monotonic()
    try:
        obs = sc.drive(sb)
        if obs.get("skip"):
            return record(sc, "skip", [], {}, time.monotonic() - started, obs["skip"])
        checks = mark_known(sc.name, sc.check(obs))
        return record(sc, verdict(checks), checks, obs.get("metrics", {}), time.monotonic() - started)
    except Exception as e:  # a crash of the harness is a failure, never a pass
        return record(sc, "error", [check("drive completed", False, f"{type(e).__name__}: {e}")], {},
                      time.monotonic() - started)
    finally:
        sb.close()
        if sc.tier == "host":
            stop_blender_units()
        if os.environ.get("BLENDER_KEEP") != "1":
            shutil.rmtree(root, ignore_errors=True)


def summarize(records: list[dict], blut: str) -> dict:
    counts: dict[str, int] = {}
    for r in records:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    return {
        "schema": SUMMARY_SCHEMA,
        "blut": blut,
        "counts": counts,
        "ok": all(r["status"] in ("pass", "skip", "known") for r in records),
        "scenarios": [{"scenario": r["scenario"], "status": r["status"]} for r in records],
        "failed_checks": [
            {"scenario": r["scenario"], **c} for r in records for c in r["checks"] if not c["ok"]
        ],
    }


def main(argv: list[str] | None = None) -> int:
    import scenarios  # noqa: F401  (registers every scenario)

    ap = argparse.ArgumentParser(prog="blender", description="BLUT host-queue robustness scenarios")
    ap.add_argument("--list", action="store_true", help="name every scenario, its tier and invariant")
    ap.add_argument("--tier", choices=["ci", "host", "all"], default="ci")
    ap.add_argument("--out", help="directory for <scenario>.jsonl and summary.json")
    ap.add_argument("names", nargs="*")
    args = ap.parse_args(argv)
    if args.list:
        for sc in SCENARIOS.values():
            print(f"{sc.name}\t{sc.tier}\t{sc.invariant}")
        return 0
    blut = find_blut()
    if not blut or not os.access(blut, os.X_OK):
        print("blender: no blut binary (set BLUT_BIN, or run cargo build --example blut_cli)", file=sys.stderr)
        return 2
    try:
        chosen = selected(args.names, args.tier)
    except SystemExit as e:
        print(e, file=sys.stderr)
        return 2
    out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="blender-out-"))
    out.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="blender-run-"))
    records = []
    try:
        for sc in chosen:
            print(f"blender: {sc.name} ({sc.tier}) ...", file=sys.stderr, flush=True)
            rec = run_one(sc, blut, scratch)
            records.append(rec)
            (out / f"{sc.name}.jsonl").write_text(json.dumps(rec, sort_keys=True) + "\n")
            failed = [c["name"] + (f" [{c['known']}]" if c.get("known") else "")
                      for c in rec["checks"] if not c["ok"]]
            print(f"blender: {sc.name}: {rec['status']}" + (f" ({'; '.join(failed)})" if failed else "")
                  + (f" [{rec['note']}]" if rec.get("note") else ""), file=sys.stderr, flush=True)
    finally:
        if os.environ.get("BLENDER_KEEP") == "1":
            print(f"blender: sandboxes kept in {scratch}", file=sys.stderr)
        else:
            shutil.rmtree(scratch, ignore_errors=True)
        if any(sc.tier == "host" for sc in chosen):
            stop_blender_units()
    summary = summarize(records, blut)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"blender: results in {out}", file=sys.stderr)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    # Run through the module, not __main__, so scenarios.py registers into
    # the same SCENARIOS it imports.
    sys.path.insert(0, str(HERE))
    import blender

    sys.exit(blender.main())
