# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Brian Lam
"""BLUT smoke run only: note which files Python opens for reading.

BLUT writes this file as `sitecustomize.py` into a folder of its own, puts that
folder first on PYTHONPATH and names a log file in $BLUT_OPENS. A real run never
gets it. It uses the standard library alone and runs on Python 3.10 or newer.

One audit hook on the `open` event appends the absolute path of each file opened
for reading to the log, separated by NUL bytes, once per process. It sees every
file Python opens, in worker processes too (they inherit the hook when forked, and
load this file again when spawned), however briefly the file stays open. It does
not see files that a C library opens by itself.

Then it loads the next `sitecustomize` on sys.path, if there is one, so a project's
own still runs; when there is none it puts itself back in sys.modules.
"""

import os
import sys


def _watch():
    log = os.environ.get("BLUT_OPENS")
    if not log:
        return
    fd = os.open(log, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    seen, busy = set(), [False]

    def hook(event, args):
        if event != "open" or busy[0]:
            return
        path, _mode, flags = args
        if not isinstance(path, (str, bytes)):
            return
        if (flags or 0) & (os.O_WRONLY | os.O_RDWR):
            return
        busy[0] = True
        try:
            path = os.path.abspath(os.fsdecode(path))
            if path not in seen:
                seen.add(path)
                os.write(fd, (path + "\0").encode(errors="surrogateescape"))
        except Exception:  # noqa: BLE001 - a log failure must never break the program
            pass
        finally:
            busy[0] = False

    sys.addaudithook(hook)


def _next():
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != here]
    me = sys.modules.pop("sitecustomize", None)
    try:
        import sitecustomize  # noqa: F401
    except ImportError as error:
        # Only "there is none" is quiet; an import error inside the project's
        # own sitecustomize is reported as Python reports it.
        if error.name != "sitecustomize":
            raise
    if me is not None:
        sys.modules.setdefault("sitecustomize", me)


_watch()
_next()
