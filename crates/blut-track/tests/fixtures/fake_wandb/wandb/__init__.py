# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Brian Lam
"""A fake ``wandb`` for blut-track's bridge tests: records every call as one
JSON line in ``$FAKE_TRACKER_LOG``. Never writes a credential as it is, only
reversed, so a test can check the value while a scan for it finds nothing.

- ``$FAKE_CRASH_LOG_AT=N``: the process dies (``os._exit``) at the Nth
  ``log`` call, counted across processes in ``$FAKE_CRASH_COUNTER``, before
  recording it.
- A ``log`` whose data has the key ``explode`` raises an error whose message
  holds the data.
- ``Settings`` takes the fields wandb 0.31.3's ``wandb.Settings`` has of the
  ones the bridge sets, and refuses any other, as the real one does
  (``extra="forbid"``). ``$FAKE_WANDB_SETTINGS=refuse`` makes it refuse all.
"""

import json
import os
import sys

__version__ = "0.0-fake"


def _reversed(value):
    return None if value is None else value[::-1]


def _cmdline():
    """This process's arguments, the long script argument shortened."""
    try:
        with open("/proc/self/cmdline", "rb") as f:
            args = f.read().decode(errors="replace").split("\0")
    except OSError:
        return None
    return [a if len(a) < 200 else "<%d chars>" % len(a) for a in args if a]


def _record(event):
    event["pid"] = os.getpid()
    with open(os.environ["FAKE_TRACKER_LOG"], "a", encoding="utf-8") as f:
        f.write(json.dumps(event, sort_keys=True) + "\n")


def _maybe_crash():
    at = os.environ.get("FAKE_CRASH_LOG_AT")
    if not at:
        return
    path = os.environ["FAKE_CRASH_COUNTER"]
    try:
        with open(path, encoding="utf-8") as f:
            count = int(f.read() or 0)
    except FileNotFoundError:
        count = 0
    count += 1
    with open(path, "w", encoding="utf-8") as f:
        f.write(str(count))
    if count == int(at):
        os._exit(9)


# Fields of wandb 0.31.3's ``Settings`` (wandb/sdk/wandb_settings.py).
_SETTINGS_FIELDS = {
    "console",
    "disable_code",
    "disable_git",
    "disable_job_creation",
    "host",
    "save_code",
    "x_disable_machine_info",
    "x_disable_meta",
    "x_disable_stats",
    "x_save_requirements",
}


class Settings(dict):
    def __init__(self, **kwargs):
        if os.environ.get("FAKE_WANDB_SETTINGS") == "refuse":
            raise ValueError("refused %r" % (kwargs,))
        unknown = set(kwargs) - _SETTINGS_FIELDS
        if unknown:
            raise ValueError("Extra inputs are not permitted: %s" % sorted(unknown))
        dict.__init__(self, kwargs)


class _Config(dict):
    def update(self, values, allow_val_change=False):
        dict.update(self, values)
        _record({"lib": "wandb", "call": "config", "id": self.run_id, "values": values})


class _Summary(dict):
    def __setitem__(self, key, value):
        dict.__setitem__(self, key, value)
        _record({"lib": "wandb", "call": "summary", "id": self.run_id, "key": key, "value": value})


class Run:
    def __init__(self, kwargs):
        self.id = kwargs["id"]
        base = os.path.join(kwargs.get("dir") or os.getcwd(), "wandb")
        # One folder per init, named as wandb names them.
        n = len(os.listdir(base)) if os.path.isdir(base) else 0
        name = "offline-run-20261214_%06d-%s" % (n, self.id)
        self.dir = os.path.join(base, name, "files")
        os.makedirs(self.dir, exist_ok=True)
        self.url = None
        self.config = _Config(kwargs.get("config") or {})
        self.config.run_id = self.id
        self.summary = _Summary()
        self.summary.run_id = self.id
        self.finished = False

    def log(self, data, step=None, commit=None):
        _maybe_crash()
        if "explode" in data:
            raise ValueError("cannot log %r" % (data,))
        _record({"lib": "wandb", "call": "log", "id": self.id, "data": data, "step": step})

    def finish(self, exit_code=None):
        self.finished = True
        _record({"lib": "wandb", "call": "finish", "id": self.id, "exit_code": exit_code})


def init(**kwargs):
    print("wandb: fake run starting")  # libraries print; the protocol must survive it
    _record(
        {
            "lib": "wandb",
            "call": "init",
            "kwargs": kwargs,
            "argv": sys.argv,
            "cmdline": _cmdline(),
            "api_key_reversed": _reversed(os.environ.get("WANDB_API_KEY")),
            "env_mode": os.environ.get("WANDB_MODE"),
            "env_names": sorted(os.environ),
            "cwd": os.getcwd(),
        }
    )
    return Run(kwargs)
