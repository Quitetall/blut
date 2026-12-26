# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Brian Lam
"""blut-track's Python bridge: W&B and Trackio mirrors (EX-sinks-py).

Embedded in the ``blut-track`` binary and run as ``python -u -c <this file>``,
one process per configured sink. It speaks JSON lines: one request per line on
stdin, one reply per line on a private copy of stdout. Library output (W&B and
Trackio print) goes to stderr, which the sidecar sends to a log file.

Requests are ``{"id": N, "op": OP, ...}``; replies are ``{"id": N, "ok": true,
...}`` or ``{"id": N, "ok": false, "error": TEXT}``. An error text is written
here from the operation and the exception's class: it never holds a request's
values, nor an exception's message, which may echo them.

Ops:

- ``hello``: ``kind`` (``wandb`` or ``trackio``), ``settings``, ``floor_dir``.
  Imports the library and answers its version. Must come first.
- ``open``: ``request`` (root run uid, project, run name, tags, known id).
  Records the run under ``floor_dir`` and answers the external id, the
  container, the floor and whether it was new.
- ``floor``: ``external_id``. What this bridge has logged for the run.
- ``send``: ``external_id``, ``metrics``, ``params``, ``tags``.
- ``status``: ``external_id``, ``status`` (running, finished, failed, killed).

Each run has a record file ``<floor_dir>/<external id>.json``: how it was
opened, the last whole ``seq`` sent (the ``blut.seq`` tag), the latest step per
key, the last ``seq`` logged per key and the param keys set. It is rewritten
(atomically) after each ``log`` call and before each reply, so a restarted
bridge, or a restarted sidecar, resumes from it without logging a value twice.
Credentials come only from the environment (``WANDB_API_KEY``, ``HF_TOKEN``,
``BLUT_TRACKIO_WRITE_TOKEN``) and are never written by this program.

A run holds what the sidecar sent and nothing the library gathers itself
(EMIT-S3, EMIT-S4): a W&B run is opened with ``WANDB_SETTINGS`` (no system
metadata, system metrics, console, git state, code or requirements; the host
named ``blut-track``), and a Trackio run with ``TRACKIO_QUIET`` (no GPU or CPU
metrics, no console capture, no dashboard). An off-box sink whose library does
not take one of them opens no run.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import re
import subprocess
import sys

# Never import from the working directory.
sys.path[:] = [p for p in sys.path if p not in ("", ".", os.getcwd())]

SEQ_TAG = "blut.seq"
TAG_PREFIX = "blut.tag."
SUMMARY_PREFIX = "summary/"
ID_RE = re.compile(r"^[A-Za-z0-9_~-][A-Za-z0-9._~-]{0,255}$")
STATUSES = ("running", "finished", "failed", "killed")
SYNC_TIMEOUT_SECS = 600

# ``wandb.Settings`` fields, as wandb 0.31.3 names them (wandb_settings.py):
# the offline folder a sync uploads holds no file the library wrote of this
# machine (wandb-metadata.json, output.log, requirements.txt, code, a git diff)
# and no system metrics; ``host`` is what its run record names instead of
# ``socket.gethostname()``.
WANDB_SETTINGS = {
    "x_disable_meta": True,
    "x_disable_stats": True,
    "x_disable_machine_info": True,
    "console": "off",
    "disable_git": True,
    "disable_code": True,
    "save_code": False,
    "x_save_requirements": False,
    "disable_job_creation": True,
    "host": "blut-track",
}

# ``trackio.init`` arguments, as trackio 0.47.0 names them (trackio/init.py):
# no GPU or CPU metrics of this process, no console capture, no dashboard.
TRACKIO_QUIET = {
    "auto_log_gpu": False,
    "auto_log_cpu": False,
    "capture_console": False,
    "embed": False,
}


class BridgeError(Exception):
    """An error whose text is written here and holds no run data."""


def _protocol_stream():
    """A private copy of stdout for replies; fd 1 and ``sys.stdout`` go to
    stderr, so a library that prints cannot break the protocol."""
    fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return os.fdopen(fd, "w", encoding="utf-8", buffering=1)


def _accepts(fn, name):
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return True
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    return name in params


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class Records:
    """The per-run record files."""

    def __init__(self, root):
        self.root = root
        os.makedirs(root, mode=0o700, exist_ok=True)

    def _path(self, external_id):
        if not isinstance(external_id, str) or not ID_RE.match(external_id):
            raise BridgeError("the external id is not a plain name")
        return os.path.join(self.root, external_id + ".json")

    def load(self, external_id):
        path = self._path(external_id)
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            raise BridgeError("a run record does not read") from None

    def save(self, external_id, record):
        path = self._path(external_id)
        tmp = path + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(record, f, sort_keys=True)
        os.replace(tmp, path)


def _floor(record):
    return {
        "seq": record.get("seq"),
        "steps": record.get("steps", {}),
        "params": sorted(record.get("params", [])),
    }


class Bridge:
    def __init__(self):
        self.kind = None
        self.lib = None
        self.settings = {}
        self.records = None
        self.runs = {}

    # -- ops -----------------------------------------------------------------

    def hello(self, req):
        if self.kind is not None:
            raise BridgeError("hello was already sent")
        kind = req.get("kind")
        if kind not in ("wandb", "trackio"):
            raise BridgeError("unknown sink kind")
        settings = req.get("settings") or {}
        floor_dir = req.get("floor_dir")
        if not isinstance(settings, dict) or not isinstance(floor_dir, str) or not floor_dir:
            raise BridgeError("hello needs settings and floor_dir")
        try:
            lib = __import__(kind)
        except Exception as exc:  # noqa: BLE001 - any import failure
            raise BridgeError("import %s failed: %s" % (kind, type(exc).__name__)) from None
        self.kind, self.lib, self.settings = kind, lib, settings
        self.records = Records(floor_dir)
        return {
            "python": sys.version.split()[0],
            "library": str(getattr(lib, "__version__", "unknown")),
        }

    def open(self, req):
        request = req.get("request")
        if not isinstance(request, dict):
            raise BridgeError("open needs a request")
        root = request.get("root_run_uid")
        if not isinstance(root, str) or not ID_RE.match(root):
            raise BridgeError("the root run uid is not a plain name")
        known = request.get("known_id")
        if isinstance(known, str) and known:
            external_id = known
        elif self.kind == "wandb":
            external_id = "blut-" + root
        else:
            external_id = root
        record = self.records.load(external_id)
        created = record is None
        if record is None:
            record = {"seq": None, "steps": {}, "params": []}
        record["open"] = {
            "root_run_uid": root,
            "project": request.get("project") or self.settings.get("project") or "blut",
            "run_name": request.get("run_name") or root,
            "tags": [list(t) for t in request.get("tags", []) if len(t) == 2],
        }
        self.records.save(external_id, record)
        if self.kind == "wandb":
            self._ensure(external_id, record, {})
        url = None
        handle = self.runs.get(external_id)
        if handle is not None:
            url = getattr(handle, "url", None)
        project = record["open"]["project"]
        entity = self.settings.get("entity")
        return {
            "external_id": external_id,
            "container_id": "%s/%s" % (entity, project) if entity else project,
            "url": url if isinstance(url, str) else None,
            "floor": _floor(record),
            "created": created,
        }

    def floor(self, req):
        record = self.records.load(req.get("external_id"))
        if record is None:
            raise BridgeError("unknown run")
        return {"floor": _floor(record)}

    def send(self, req):
        external_id = req.get("external_id")
        record = self._record(external_id)
        params = [p for p in req.get("params", []) if len(p) == 2]
        tags = [t for t in req.get("tags", []) if len(t) == 2]
        metrics = req.get("metrics", [])
        new_params = {}
        for key, value in params:
            if key not in record["params"] and key not in new_params:
                new_params[key] = value
        config = dict(new_params)
        seq_tag = None
        for key, value in tags:
            if key == SEQ_TAG:
                try:
                    seq_tag = int(value)
                except (TypeError, ValueError):
                    raise BridgeError("the blut.seq tag is not a number") from None
            else:
                config[key] = value
        if self.kind == "trackio" and external_id not in self.runs and not metrics:
            # Trackio takes its config at init: hold it until the first value.
            record.setdefault("config", {}).update(config)
            record["params"] = sorted(set(record.get("params", [])) | set(new_params))
            self.records.save(external_id, record)
            return {}
        handle = self._ensure(external_id, record, config)
        if config:
            self._config_update(handle, config)

        floor_seq = record.get("seq")
        groups = {}
        summary = {}
        for m in metrics:
            key, value = m.get("key"), m.get("value")
            if not isinstance(key, str) or not _finite(value):
                continue
            seq = m.get("seq")
            if seq is None:
                if key.startswith(SUMMARY_PREFIX):
                    key = key[len(SUMMARY_PREFIX):]
                summary[key] = value
                continue
            if floor_seq is not None and seq <= floor_seq:
                continue
            group = groups.setdefault(seq, {"values": {}, "step": m.get("step"), "epoch": m.get("epoch")})
            group["values"][key] = value
        steps = record.setdefault("steps", {})
        for m in metrics:
            key, step = m.get("key"), m.get("step")
            if isinstance(key, str) and isinstance(step, int):
                steps[key] = max(step, steps.get(key, step))
        # A value is logged once per (key, seq): the record is saved after
        # each log call, so a bridge that dies in the middle of a send and
        # gets it again skips what it already logged.
        logged = record.setdefault("logged", {})
        for seq in sorted(groups):
            group = groups[seq]
            data = dict(
                (k, v) for k, v in group["values"].items() if logged.get(k, -1) < seq
            )
            if not data:
                continue
            if group["step"] is not None:
                data["blut/step"] = group["step"]
            if group["epoch"] is not None:
                data["blut/epoch"] = group["epoch"]
            self._log(handle, data, seq)
            for key in group["values"]:
                logged[key] = max(seq, logged.get(key, seq))
            self.records.save(external_id, record)
        if summary:
            self._summary(handle, summary, record)
        if seq_tag is not None and (floor_seq is None or seq_tag > floor_seq):
            record["seq"] = seq_tag
        record["params"] = sorted(set(record.get("params", [])) | set(new_params))
        record["closed"] = False
        self.records.save(external_id, record)
        return {}

    def status(self, req):
        external_id = req.get("external_id")
        status = req.get("status")
        if status not in STATUSES:
            raise BridgeError("unknown status")
        record = self._record(external_id)
        if status == "running":
            record["closed"] = False
            self.records.save(external_id, record)
            if self.kind == "wandb":
                self._ensure(external_id, record, {})
            return {}
        handle = self._ensure(external_id, record, {})
        self._summary(handle, {"blut/outcome": status}, record)
        run_dir = self._finish(handle, status)
        self.runs.pop(external_id, None)
        record["closed"] = True
        self.records.save(external_id, record)
        if self.kind == "wandb" and self.settings.get("sync") == "on-finish":
            self._wandb_sync(run_dir, record)
        return {}

    def close_all(self):
        """At end of input: flush every open run. A later attempt resumes it."""
        for handle in list(self.runs.values()):
            try:
                if self.kind == "wandb":
                    handle.finish()
                else:
                    self._finish(handle, "running")
            except Exception:  # noqa: BLE001 - best effort at exit
                pass
        self.runs.clear()

    # -- the libraries ------------------------------------------------------

    def _record(self, external_id):
        record = self.records.load(external_id)
        if record is None or "open" not in record:
            raise BridgeError("unknown run")
        return record

    def _ensure(self, external_id, record, params):
        handle = self.runs.get(external_id)
        if handle is not None:
            return handle
        opened = record["open"]
        tags = dict((k, v) for k, v in opened.get("tags", []))
        group = tags.get("blut.experiment") or tags.get("blut.group")
        config = dict(tags)
        config.update(record.get("config", {}))
        config.update(params)
        if self.kind == "wandb":
            kwargs = {
                "project": opened["project"],
                "entity": self.settings.get("entity"),
                "id": external_id,
                "name": opened["run_name"],
                "group": group,
                "job_type": tags.get("blut.arm"),
                "tags": [k[len(TAG_PREFIX):][:64] for k in tags if k.startswith(TAG_PREFIX)],
                "config": config,
                "mode": "offline",
                "dir": self.settings.get("dir"),
                "resume": "allow",
                "reinit": "create_new",
            }
            settings = self._wandb_settings()
            if settings is not None:
                kwargs["settings"] = settings
        else:
            kwargs = {
                "project": opened["project"],
                "name": opened["run_name"],
                "group": group,
                "config": config,
                "resume": "allow",
            }
            space_id = self.settings.get("space_id")
            server_url = self.settings.get("server_url")
            if space_id:
                kwargs["space_id"] = space_id
            if server_url:
                token = os.environ.get("BLUT_TRACKIO_WRITE_TOKEN")
                if token:
                    from urllib.parse import quote

                    server_url = "%s?write_token=%s" % (server_url, quote(token, safe=""))
                kwargs["server_url"] = server_url
            for needed in ("space_id", "server_url"):
                if needed in kwargs and not _accepts(self.lib.init, needed):
                    raise BridgeError("this trackio has no %s" % needed)
            for name, value in TRACKIO_QUIET.items():
                if _accepts(self.lib.init, name):
                    kwargs[name] = value
                elif self.off_box:
                    raise BridgeError("this trackio has no %s" % name)
        kwargs = dict((k, v) for k, v in kwargs.items() if v is not None)
        if not _accepts(self.lib.init, "group"):
            kwargs.pop("group", None)
        try:
            handle = self.lib.init(**kwargs)
        except BridgeError:
            raise
        except Exception as exc:  # noqa: BLE001 - never echo its message
            raise BridgeError("%s.init failed: %s" % (self.kind, type(exc).__name__)) from None
        self.runs[external_id] = handle
        if self.kind == "wandb":
            self._own_folder(external_id, record, handle)
        return handle

    @property
    def off_box(self):
        """Whether this sink sends off the machine: the sidecar says so, and a
        hello that does not is read as off-box."""
        return self.settings.get("off_box") is not False

    def _wandb_settings(self):
        """``WANDB_SETTINGS`` as a ``wandb.Settings``. A wandb that cannot take
        them opens no run off-box; a local one opens with its defaults, since
        its folder never leaves."""
        try:
            return self.lib.Settings(**WANDB_SETTINGS)
        except Exception as exc:  # noqa: BLE001 - never echo its message
            if self.off_box:
                raise BridgeError(
                    "this wandb does not take the settings: %s" % type(exc).__name__
                ) from None
            return None

    def _own_folder(self, external_id, record, handle):
        """Record the offline folder this init wrote in the run's record: the
        folders a sync may upload are the ones this bridge's records name, so
        a folder another bridge wrote (the same sink while it was local) never
        leaves."""
        files = getattr(handle, "dir", None)
        if not isinstance(files, str) or not files:
            return
        folder = os.path.basename(os.path.dirname(files.rstrip("/")))
        folders = record.setdefault("folders", [])
        if folder and folder not in folders:
            folders.append(folder)
            self.records.save(external_id, record)

    def _call(self, what, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - never echo its message
            raise BridgeError("%s.%s failed: %s" % (self.kind, what, type(exc).__name__)) from None

    def _log(self, handle, data, seq):
        log = getattr(handle, "log", None)
        if log is None:
            log = self.lib.log
        if _accepts(log, "step"):
            self._call("log", log, data, step=seq)
        else:
            self._call("log", log, data)

    def _config_update(self, handle, values):
        config = getattr(handle, "config", None)
        if config is None:
            return
        update = getattr(config, "update", None)
        if update is None:
            return
        if self.kind == "wandb":
            self._call("config.update", update, values, allow_val_change=True)
        else:
            self._call("config.update", update, values)

    def _summary(self, handle, values, record):
        if self.kind == "wandb":
            summary = getattr(handle, "summary", None)
            if summary is not None:
                for key, value in values.items():
                    self._call("summary", summary.__setitem__, key, value)
            return
        numbers = dict(
            (SUMMARY_PREFIX + k, v) for k, v in values.items() if _finite(v)
        )
        if numbers:
            self._log(handle, numbers, record.get("seq") or 0)

    def _finish(self, handle, status):
        run_dir = None
        if self.kind == "wandb":
            files = getattr(handle, "dir", None)
            if isinstance(files, str) and files:
                run_dir = os.path.dirname(files.rstrip("/"))
            code = 0 if status in ("finished", "running") else 1
            self._call("finish", handle.finish, exit_code=code)
        else:
            finish = getattr(handle, "finish", None) or self.lib.finish
            self._call("finish", finish)
        return run_dir

    def _wandb_sync(self, run_dir, record):
        """Upload every offline folder this bridge's record names for the
        run: each process that opened it (a restarted bridge, a new sidecar,
        a resumed attempt) wrote its own ``offline-run-<time>-<id>`` folder,
        and recorded it. A folder of the same id the record does not name
        (the same sink's, while it was local) is never uploaded. ``wandb
        sync`` skips the ones it already uploaded."""
        if not run_dir or not os.path.isdir(run_dir):
            raise BridgeError("wandb sync: the offline run directory is missing")
        base = os.path.dirname(run_dir)
        folders = sorted(
            os.path.join(base, name)
            for name in record.get("folders", [])
            if os.path.isdir(os.path.join(base, name))
        )
        if not folders:
            raise BridgeError("wandb sync: the offline run directory is missing")
        try:
            done = subprocess.run(
                [sys.executable, "-m", "wandb", "sync"] + folders,
                stdin=subprocess.DEVNULL,
                stdout=sys.stderr,
                stderr=sys.stderr,
                timeout=SYNC_TIMEOUT_SECS,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise BridgeError("wandb sync timed out") from None
        except OSError as exc:
            raise BridgeError("wandb sync did not start: %s" % type(exc).__name__) from None
        if done.returncode != 0:
            raise BridgeError("wandb sync failed (exit %d)" % done.returncode)


OPS = ("hello", "open", "floor", "send", "status")


def main():
    out = _protocol_stream()
    bridge = Bridge()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            if not isinstance(req, dict):
                raise BridgeError("bad request")
            req_id = req.get("id")
            op = req.get("op")
            if op not in OPS:
                raise BridgeError("unknown op")
            if op != "hello" and bridge.kind is None:
                raise BridgeError("hello must come first")
            body = getattr(bridge, op)(req)
            reply = {"id": req_id, "ok": True}
            reply.update(body)
        except BridgeError as exc:
            reply = {"id": req_id, "ok": False, "error": str(exc)}
        except ValueError:
            reply = {"id": req_id, "ok": False, "error": "bad request"}
        except Exception as exc:  # noqa: BLE001 - never echo its message
            reply = {"id": req_id, "ok": False, "error": "internal error: %s" % type(exc).__name__}
        out.write(json.dumps(reply, allow_nan=False) + "\n")
        out.flush()
    bridge.close_all()


if __name__ == "__main__":
    main()
