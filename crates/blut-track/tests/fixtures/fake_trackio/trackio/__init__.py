# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Brian Lam
"""A fake ``trackio`` for blut-track's bridge tests: records every call as one
JSON line in ``$FAKE_TRACKER_LOG``. A write token in ``server_url`` is
recorded only reversed."""

import json
import os
import sys

__version__ = "0.0-fake"

_current = None


def _record(event):
    event["pid"] = os.getpid()
    with open(os.environ["FAKE_TRACKER_LOG"], "a", encoding="utf-8") as f:
        f.write(json.dumps(event, sort_keys=True) + "\n")


class Run:
    def __init__(self, name):
        self.name = name
        self.config = {}

    def log(self, metrics, step=None):
        _record({"lib": "trackio", "call": "log", "name": self.name, "data": metrics, "step": step})

    def finish(self):
        _record({"lib": "trackio", "call": "finish", "name": self.name})


def init(
    project,
    name=None,
    group=None,
    space_id=None,
    server_url=None,
    config=None,
    resume="never",
    embed=True,
    auto_log_gpu=None,
    auto_log_cpu=None,
    capture_console=None,
):
    global _current
    print("* Trackio project initialized")  # the real one prints too
    token_reversed = None
    if server_url and "?write_token=" in server_url:
        server_url, token = server_url.split("?write_token=", 1)
        token_reversed = token[::-1]
    _record(
        {
            "lib": "trackio",
            "call": "init",
            "project": project,
            "name": name,
            "group": group,
            "space_id": space_id,
            "server_url": server_url,
            "write_token_reversed": token_reversed,
            "config": config,
            "resume": resume,
            "argv": sys.argv,
            "env_space_id": os.environ.get("TRACKIO_SPACE_ID"),
            "env_server_url": os.environ.get("TRACKIO_SERVER_URL"),
            "env_dir": os.environ.get("TRACKIO_DIR"),
            "env_names": sorted(os.environ),
            "env_gradio_share": os.environ.get("GRADIO_SHARE"),
            "env_gradio_server_name": os.environ.get("GRADIO_SERVER_NAME"),
            "embed": embed,
            "auto_log_gpu": auto_log_gpu,
            "auto_log_cpu": auto_log_cpu,
            "capture_console": capture_console,
        }
    )
    _current = Run(name)
    return _current


def log(metrics, step=None):
    _current.log(metrics, step=step)


def finish():
    _current.finish()
