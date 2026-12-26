# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Brian Lam
"""``blut_sdk.track``: a small wandb-style tracking API (CONTRACT.md §9 to §12).

A clean-room subset of the ``wandb`` calls a training script makes, written with
the standard library only, so an existing script can switch with one line::

    import blut_sdk.track as wandb

    run = wandb.init(project="demo", config={"lr": 1e-3}, tags=["baseline"])
    for step in range(100):
        wandb.log({"loss": loss, "val": {"acc": acc}}, step=step)
    run.summary["best_acc"] = best
    wandb.finish()

Where the values go:

- Under BLUT (``BLUT_TRACK=1``) every call prints one CONTRACT 1.2 line, flushed,
  on the process's real stdout (``sys.__stdout__``), and the engine records it.
  ``Run.id`` is ``BLUT_JOB_ID``, which a ``plan resume`` does not change (D12),
  and ``Run.dir`` is ``BLUT_RUN_DIR``.
- Standalone, the SDK writes the records the engine would have written (§11) to
  ``<dir or ./blut-runs>/<uid>/track/metrics.jsonl`` and ``params.jsonl``, with
  ``source`` and ``origin`` ``sdk``. Each record's ``restricted`` is what the
  engine would have read of its line's ``data_class`` (docs/EXPORT_BOUNDARY.md
  §9): only a config can carry one, since ``log`` keeps numbers only. ``uid`` is the nanosecond clock in hex and 8
  random hex digits, so two runs started in the same second never share it.

Values: booleans are dropped; a value that is not finite becomes ``"nan"``,
``"inf"`` or ``"-inf"``; nested dicts are flattened with ``/``; anything that is
not a number (images, tables, strings) is skipped with one warning per key. An
explicit ``step`` that does not increase is warned about and dropped. Only rank 0
(``RANK`` unset or ``0``) records anything, and ``mode="disabled"`` records
nothing; both still return a working run.

Nothing here opens a socket, starts a thread or talks to a tracker service.
"""

from __future__ import annotations

import atexit
import fnmatch
import json
import math
import numbers
import os
import secrets
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Iterator, Mapping, MutableMapping

__all__ = [
    "Config",
    "Run",
    "Summary",
    "define_metric",
    "finish",
    "identity",
    "init",
    "log",
    "run",
]

#: The run started by the last `init`, until `finish`. ``None`` before.
run: "Run | None" = None

CONTRACT_VERSION = 1
#: `step`, `epoch` and `total` say where a line is; they are never values (§9).
COORDINATES = ("step", "epoch", "total")
#: String keys a `BLUT_METRIC` line may carry besides values (§9).
LABELS = ("kind", "phase")
#: The run ledger's identity keys (§9): strings, and lists of strings.
IDENTITY_STR_KEYS = (
    "trainer_run_id",
    "git_sha",
    "config_fingerprint",
    "pccp_change_id",
    "attestation_ref",
)
IDENTITY_LIST_KEYS = ("checkpoint_sha256", "ledger_rows")
#: The order of `blut_types::track::TrackIdentity`'s fields, for the records.
_IDENTITY_ORDER = (
    "trainer_run_id",
    "git_sha",
    "config_fingerprint",
    "checkpoint_sha256",
    "pccp_change_id",
    "attestation_ref",
    "ledger_rows",
)
_MODES = ("online", "offline", "disabled", "shared")
_SUMMARY_KINDS = ("min", "max", "mean", "last", "first", "none")
_STANDALONE_ROOT = "blut-runs"
_STANDALONE_STAGE = "main"


class TrackWarning(UserWarning):
    """A value or a call `blut_sdk.track` dropped instead of recording."""


def _warn(message: str) -> None:
    warnings.warn(message, TrackWarning, stacklevel=3)


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


def new_uid() -> str:
    """A standalone run's id: the nanosecond clock in hex, then 8 random hex digits."""
    return f"{time.time_ns():016x}{secrets.token_hex(4)}"


# ---------------------------------------------------------------------------
# Values


def _number(value: Any) -> "int | float | None":
    """A real number as an int or float, else None. Booleans are not numbers."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return float(value)
    item = getattr(value, "item", None)
    if callable(item) and getattr(value, "ndim", 0) == 0:
        # A 0-d numpy array or torch tensor; never imported, only duck-typed.
        try:
            inner = item()
        except Exception:
            return None
        return _number(inner)
    return None


def _wire(value: "int | float") -> "int | float | str":
    """A number as it goes on the wire: the three strings for non-finite floats."""
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "nan"
        return "inf" if value > 0 else "-inf"
    return value


def _json_safe(value: Any) -> Any:
    """A params value made writable as strict JSON: string keys, no bare NaN."""
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if value is None or isinstance(value, (bool, str)):
        return value
    number = _number(value)
    if number is not None:
        return _wire(number)
    return str(value)


def _flatten(data: Mapping[str, Any], sep: str, prefix: str = "") -> Iterator[tuple[str, Any]]:
    for key, value in data.items():
        name = f"{prefix}{sep}{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            yield from _flatten(value, sep, name)
        else:
            yield name, value


def _dumps(payload: Any) -> str:
    # The §12 encoding: sorted keys, no spaces, strict JSON.
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _marked_restricted(payload: Any) -> bool:
    """Whether the engine would read ``payload`` as marked restricted.

    ``blut_types::trust::line_marked_restricted``: a ``data_class`` on the
    payload, or on its ``update``, that is not a string or does not name
    ``public`` or ``internal`` (any ASCII case, white space around it ignored).
    Only ASCII white space is stripped, so this is never laxer than the engine.
    """

    def marked(value: Any) -> bool:
        if not isinstance(value, dict) or "data_class" not in value:
            return False
        cls = value["data_class"]
        if not isinstance(cls, str):
            return True
        word = "".join(
            chr(ord(c) + 32) if "A" <= c <= "Z" else c for c in cls.strip(" \t\n\r\x0b\x0c")
        )
        return word not in ("public", "internal")

    return marked(payload) or (isinstance(payload, dict) and marked(payload.get("update")))


def _record(payload: Mapping[str, Any]) -> str:
    # Records keep their field order, as the engine's serde structs write them.
    return json.dumps(payload, separators=(",", ":"), allow_nan=False)


def _as_dict(config: Any) -> dict:
    if config is None:
        return {}
    if isinstance(config, Mapping):
        return dict(config)
    if hasattr(config, "__dict__"):  # argparse.Namespace and friends
        return dict(vars(config))
    raise TypeError(f"config must be a mapping or a namespace, not {type(config).__name__}")


# ---------------------------------------------------------------------------
# Where lines go


class _Sink:
    """Where a run's lines go. The base class drops everything (disabled, rank > 0)."""

    def params(self, params: dict) -> None:
        pass

    def metric(self, coords: dict, labels: dict, values: dict) -> None:
        pass

    def identity(self, fields: dict) -> None:
        pass

    def summary(self, values: dict) -> None:
        pass

    def close(self) -> None:
        pass


class _StdoutSink(_Sink):
    """Under BLUT: one prefixed line per call on the real stdout, flushed."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._line(f"BLUT_CONTRACT {CONTRACT_VERSION}")

    def _line(self, text: str) -> None:
        stream = sys.__stdout__ if sys.__stdout__ is not None else sys.stdout
        with self._lock:
            # One write per line, so another thread's print cannot split it.
            stream.write(text + "\n")
            stream.flush()

    def _emit(self, prefix: str, payload: dict) -> None:
        self._line(f"{prefix} {_dumps(payload)}")

    def params(self, params: dict) -> None:
        self._emit("BLUT_PARAMS", _json_safe(params))

    def metric(self, coords: dict, labels: dict, values: dict) -> None:
        self._emit("BLUT_METRIC", {**values, **labels, **coords})

    def identity(self, fields: dict) -> None:
        self._emit("BLUT_IDENTITY", fields)

    def summary(self, values: dict) -> None:
        self._emit("BLUT_SUMMARY", values)


class _FileSink(_Sink):
    """Standalone: the §11 records, as the engine would have written them."""

    def __init__(self, track_dir: Path, node_idx: int, stage: str) -> None:
        self._dir = track_dir
        self._node_idx = node_idx
        self._stage = stage
        self._lock = threading.Lock()
        self._files: dict[str, Any] = {}
        self._seq = self._last_seq() + 1

    def _last_seq(self) -> int:
        path = self._dir / "metrics.jsonl"
        last = -1
        if path.is_file():
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue  # a torn last line from a crash
                    if isinstance(rec, dict) and rec.get("kind") == "metric":
                        seq = rec.get("seq")
                        if isinstance(seq, int) and seq > last:
                            last = seq
        return last

    def last_step(self) -> "int | None":
        path = self._dir / "metrics.jsonl"
        last = None
        if path.is_file():
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(rec, dict) and isinstance(rec.get("step"), int):
                        last = rec["step"] if last is None else max(last, rec["step"])
        return last

    def _write(self, name: str, record: dict) -> None:
        with self._lock:
            fh = self._files.get(name)
            if fh is None:
                self._dir.mkdir(parents=True, exist_ok=True)
                path = self._dir / name
                torn = path.is_file() and path.stat().st_size > 0 and not _ends_with_newline(path)
                fh = path.open("a", encoding="utf-8", newline="\n")
                if torn:
                    fh.write("\n")
                self._files[name] = fh
            fh.write(_record(record) + "\n")
            fh.flush()

    def params(self, params: dict) -> None:
        safe = _json_safe(params)
        flat = dict(sorted(_flatten(safe, ".")))
        self._write(
            "params.jsonl",
            {
                "kind": "params",
                "at_ms": _now_ms(),
                "node_idx": self._node_idx,
                "stage": self._stage,
                "origin": "sdk",
                "params": flat,
                "restricted": _marked_restricted(safe),
            },
        )

    def metric(self, coords: dict, labels: dict, values: dict) -> None:
        if not values:
            return  # coordinates alone are progress, not a point (§11)
        with self._lock:
            seq = self._seq
            self._seq += 1
        record: dict[str, Any] = {
            "kind": "metric",
            "v": 1,
            "seq": seq,
            "at_ms": _now_ms(),
            "node_idx": self._node_idx,
            "stage": self._stage,
        }
        for key in COORDINATES:
            if key in coords:
                record[key] = coords[key]
        if "kind" in labels:
            record["event"] = labels["kind"]
        if "phase" in labels:
            record["phase"] = labels["phase"]
        record["source"] = "sdk"
        record["values"] = _record_values(values)
        record["restricted"] = False
        self._write("metrics.jsonl", record)

    def identity(self, fields: dict) -> None:
        ordered = {k: fields[k] for k in _IDENTITY_ORDER if k in fields}
        self._write(
            "params.jsonl",
            {
                "kind": "identity",
                "at_ms": _now_ms(),
                "node_idx": self._node_idx,
                "stage": self._stage,
                "identity": ordered,
                "restricted": False,
            },
        )

    def summary(self, values: dict) -> None:
        self._write(
            "metrics.jsonl",
            {
                "kind": "summary",
                "at_ms": _now_ms(),
                "node_idx": self._node_idx,
                "stage": self._stage,
                "values": _record_values(values),
                "restricted": False,
            },
        )

    def close(self) -> None:
        with self._lock:
            for fh in self._files.values():
                fh.close()
            self._files.clear()


def _ends_with_newline(path: Path) -> bool:
    with path.open("rb") as fh:
        fh.seek(-1, os.SEEK_END)
        return fh.read(1) == b"\n"


def _record_values(values: Mapping[str, Any]) -> dict:
    # The engine stores values as f64, so an int is written as a float.
    return {k: (float(v) if isinstance(v, int) else v) for k, v in sorted(values.items())}


# ---------------------------------------------------------------------------
# Proxies


class Config(MutableMapping):
    """``run.config``: a dict whose writes print ``BLUT_PARAMS`` lines.

    ``config.update(d)`` records ``d``; ``config[k] = v`` and ``config.k = v``
    record ``{k: v}``. Reading never records anything.
    """

    def __init__(self, run: "Run", initial: dict) -> None:
        object.__setattr__(self, "_run", run)
        object.__setattr__(self, "_data", dict(initial))

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self.update({key: value})

    def __delitem__(self, key: str) -> None:
        del self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __getattr__(self, key: str) -> Any:
        try:
            return self._data[key]
        except KeyError:
            raise AttributeError(key) from None

    def __setattr__(self, key: str, value: Any) -> None:
        self.update({key: value})

    def __repr__(self) -> str:
        return f"Config({self._data!r})"

    def update(self, other: Any = (), /, **kwargs: Any) -> None:  # type: ignore[override]
        if isinstance(other, Mapping) or hasattr(other, "keys"):
            changes = {k: other[k] for k in other.keys()}
        elif hasattr(other, "__dict__") and not isinstance(other, (list, tuple)):
            changes = dict(vars(other))
        else:
            changes = dict(other)
        changes.update(kwargs)
        if not changes:
            return
        self._data.update(changes)
        self._run._sink.params(changes)

    def as_dict(self) -> dict:
        return dict(self._data)


class Summary(MutableMapping):
    """``run.summary``: the run's headline values, printed once at `finish`.

    It holds only what the program sets, plus what a `define_metric` with a
    ``summary`` asks for; values are numbers (or the three strings once printed).
    """

    def __init__(self) -> None:
        self._data: dict[str, Any] = {}

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._data[key] = value

    def __delitem__(self, key: str) -> None:
        del self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"Summary({self._data!r})"


class _Aggregate:
    __slots__ = ("first", "last", "min", "max", "total", "count")

    def __init__(self, value: float) -> None:
        self.first = self.last = self.min = self.max = value
        self.total = value
        self.count = 1

    def add(self, value: float) -> None:
        self.last = value
        self.min = min(self.min, value)
        self.max = max(self.max, value)
        self.total += value
        self.count += 1

    def get(self, kind: str) -> float:
        if kind == "mean":
            return self.total / self.count
        return getattr(self, kind)


class MetricDefinition:
    """What `define_metric` returns: the name and the options it was given."""

    def __init__(self, name: str, step_metric: "str | None", summary: "str | None", goal: "str | None") -> None:
        self.name = name
        self.step_metric = step_metric
        self.summary = summary
        self.goal = goal

    def __repr__(self) -> str:
        return f"MetricDefinition(name={self.name!r}, summary={self.summary!r})"


# ---------------------------------------------------------------------------
# The run


class Run:
    """One tracked run. Make it with `init`, never directly."""

    def __init__(
        self,
        *,
        sink: _Sink,
        id: str,
        dir: "str | None",
        project: "str | None",
        name: "str | None",
        group: "str | None",
        job_type: "str | None",
        tags: tuple,
        notes: "str | None",
        mode: str,
        step: int = 0,
    ) -> None:
        self._sink = sink
        self.id = id
        self.dir = dir
        self.project = project
        self.name = name if name is not None else id
        self.group = group
        self.job_type = job_type
        self.tags = tags
        self.notes = notes
        self.mode = mode
        self.config = Config(self, {})
        self.summary = Summary()
        self.exit_code: "int | None" = None
        self._lock = threading.RLock()
        self._next_step = step  # the step an implicit log goes at
        self._last_step: "int | None" = step - 1 if step > 0 else None
        self._pending: dict[str, Any] = {}
        self._pending_step: "int | None" = None
        self._warned: set[str] = set()
        self._definitions: list[MetricDefinition] = []
        self._aggregates: dict[str, _Aggregate] = {}
        self._finished = False

    @property
    def step(self) -> int:
        """The step the next `log` without ``step`` goes at."""
        return self._next_step

    @property
    def disabled(self) -> bool:
        return type(self._sink) is _Sink

    def __enter__(self) -> "Run":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.finish(1 if exc_type is not None else 0)

    def __repr__(self) -> str:
        return f"<blut_sdk.track.Run id={self.id!r} mode={self.mode!r}>"

    def _warn_once(self, key: str, message: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            _warn(message)

    # -- logging -----------------------------------------------------------

    def log(self, data: Mapping[str, Any], step: "int | None" = None, commit: bool = True) -> None:
        """Record ``data`` at ``step`` (default: the run's next step).

        ``commit=False`` holds the values until a later call commits the same
        step, as wandb does. A ``step`` lower than or equal to one already
        committed is warned about and dropped.
        """
        if not isinstance(data, Mapping):
            raise TypeError(f"log() takes a dict, not {type(data).__name__}")
        with self._lock:
            if self._finished:
                self._warn_once("<finished>", "log() after finish() is dropped")
                return
            data = dict(data)
            if step is None and "step" in data:
                step = data.pop("step")
            else:
                data.pop("step", None)
            if step is not None:
                if isinstance(step, bool) or not isinstance(step, numbers.Integral):
                    raise TypeError(f"step must be an integer, not {step!r}")
                step = int(step)
                if self._pending_step is not None and step > self._pending_step:
                    self._commit()
                if self._pending_step is None and self._last_step is not None and step <= self._last_step:
                    _warn(
                        f"step {step} is not greater than the last committed step "
                        f"{self._last_step}; the values are dropped"
                    )
                    return
                target = step
            else:
                target = self._pending_step if self._pending_step is not None else self._next_step
            if self._pending_step is not None and target != self._pending_step:
                _warn(f"step {target} is lower than the held step {self._pending_step}; the values are dropped")
                return
            self._pending_step = target
            self._pending.update(data)
            if commit:
                self._commit()

    def _commit(self) -> None:
        step = self._pending_step
        data, self._pending, self._pending_step = self._pending, {}, None
        if step is None:
            return
        coords: dict[str, Any] = {"step": step}
        labels: dict[str, Any] = {}
        values: dict[str, Any] = {}
        for key, value in _flatten(data, "/"):
            if key in ("epoch", "total"):
                number = _number(value)
                if number is not None and not isinstance(value, bool) and float(number).is_integer():
                    coords[key] = int(number)
                else:
                    self._warn_once(key, f"{key!r} must be an integer; it is dropped")
                continue
            if key in LABELS:
                if isinstance(value, str):
                    labels[key] = value
                else:
                    self._warn_once(key, f"{key!r} must be a string; it is dropped")
                continue
            if isinstance(value, bool) or value is None:
                continue
            number = _number(value)
            if number is None:
                self._warn_once(
                    key,
                    f"{key!r} is a {type(value).__name__}, not a number; "
                    "blut_sdk.track records numbers only, so it is skipped",
                )
                continue
            values[key] = _wire(number)
            if isinstance(number, (int, float)) and math.isfinite(number):
                agg = self._aggregates.get(key)
                if agg is None:
                    self._aggregates[key] = _Aggregate(float(number))
                else:
                    agg.add(float(number))
        self._last_step = step
        self._next_step = step + 1
        self._sink.metric(coords, labels, values)

    def define_metric(
        self,
        name: str,
        step_metric: "str | None" = None,
        *,
        summary: "str | None" = None,
        goal: "str | None" = None,
        **_ignored: Any,
    ) -> MetricDefinition:
        """Name how a metric is summed up. ``name`` may be a glob (``val/*``).

        ``summary`` is one of ``min``, ``max``, ``mean``, ``last``, ``first``
        or ``none``: at `finish` the summary gets that aggregate of the metric's
        finite values, unless the program set the key itself. ``step_metric``
        and ``goal`` are kept on the definition and change nothing recorded:
        every point already carries its step and epoch.
        """
        if summary is not None:
            kinds = [s.strip() for s in summary.split(",") if s.strip()]
            for kind in kinds:
                if kind not in _SUMMARY_KINDS:
                    raise ValueError(f"summary must be one of {', '.join(_SUMMARY_KINDS)}, not {kind!r}")
        if goal is not None and goal not in ("minimize", "maximize"):
            raise ValueError(f"goal must be 'minimize' or 'maximize', not {goal!r}")
        definition = MetricDefinition(name, step_metric, summary, goal)
        with self._lock:
            self._definitions.append(definition)
        return definition

    def identity(self, **fields: Any) -> None:
        """Print the run ledger's identity keys (§9): strings and lists of strings."""
        clean: dict[str, Any] = {}
        for key, value in fields.items():
            if key in IDENTITY_STR_KEYS and isinstance(value, str):
                clean[key] = value
            elif (
                key in IDENTITY_LIST_KEYS
                and isinstance(value, (list, tuple))
                and all(isinstance(v, str) for v in value)
            ):
                clean[key] = list(value)
            elif key in IDENTITY_STR_KEYS or key in IDENTITY_LIST_KEYS:
                _warn(f"identity key {key!r} has the wrong type ({type(value).__name__}); it is dropped")
            else:
                _warn(f"{key!r} is not an identity key; it is dropped")
        if clean:
            with self._lock:
                self._sink.identity(clean)

    # -- the end -----------------------------------------------------------

    def _summary_values(self) -> dict:
        out: dict[str, Any] = {}
        for definition in self._definitions:
            if not definition.summary:
                continue
            kinds = [s.strip() for s in definition.summary.split(",") if s.strip()]
            for key, agg in self._aggregates.items():
                if not fnmatch.fnmatchcase(key, definition.name):
                    continue
                for kind in kinds:
                    if kind == "none":
                        continue
                    name = key if len(kinds) == 1 or kind == "last" else f"{key}/{kind}"
                    out.setdefault(name, agg.get(kind))
        for key, value in _flatten(self.summary._data, "/"):
            if isinstance(value, bool) or value is None:
                out.pop(key, None)
                continue
            number = _number(value)
            if number is None:
                self._warn_once(f"summary:{key}", f"summary {key!r} is not a number; it is skipped")
                continue
            out[key] = number
        return {k: _wire(v) for k, v in out.items()}

    def finish(self, exit_code: "int | None" = None, quiet: "bool | None" = None) -> None:
        """Commit held values, print the summary once, and close the run."""
        global run
        with self._lock:
            if self._finished:
                return
            if self._pending_step is not None:
                self._commit()
            self.exit_code = exit_code
            values = self._summary_values()
            if values:
                self._sink.summary(values)
            self._sink.close()
            self._finished = True
        if run is self:
            run = None


# ---------------------------------------------------------------------------
# The module-level calls


def _env(name: str) -> "str | None":
    value = os.environ.get(name)
    return value if value else None


def _rank_is_zero() -> bool:
    rank = _env("RANK")
    return rank is None or rank.strip() == "0"


def init(
    project: "str | None" = None,
    config: Any = None,
    *,
    name: "str | None" = None,
    group: "str | None" = None,
    job_type: "str | None" = None,
    tags: Any = None,
    notes: "str | None" = None,
    id: "str | None" = None,
    resume: "bool | str | None" = None,
    dir: "str | os.PathLike | None" = None,
    mode: "str | None" = None,
    **ignored: Any,
) -> Run:
    """Start a run and make it the module's `run`.

    Under BLUT (``BLUT_TRACK=1``) it prints ``BLUT_CONTRACT 1`` and the config
    as ``BLUT_PARAMS``. Standalone it creates ``<dir or ./blut-runs>/<uid>``;
    with ``id`` it reuses ``<dir>/<id>`` and continues its records (``resume``
    ``"must"`` needs the run to exist, ``"never"`` needs it not to). A run
    already active is finished first.
    """
    global run
    if ignored:
        _warn(f"init() ignores {', '.join(sorted(ignored))}")
    if mode is None:
        mode = "online"
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {', '.join(_MODES)}, not {mode!r}")
    if resume not in (None, True, False, "allow", "must", "never", "auto"):
        raise ValueError(f"resume must be True, False, 'allow', 'must', 'never' or 'auto', not {resume!r}")
    initial = _as_dict(config)
    tag_tuple = tuple(tags) if tags else ()
    if run is not None:
        run.finish()

    meta = dict(project=project, name=name, group=group, job_type=job_type, tags=tag_tuple, notes=notes, mode=mode)
    step = 0
    if mode == "disabled" or not _rank_is_zero():
        new = Run(sink=_Sink(), id=id or new_uid(), dir=None, **meta)
    elif _env("BLUT_TRACK") == "1":
        job_id = _env("BLUT_JOB_ID")
        if id is not None and job_id is not None and id != job_id:
            _warn(f"under BLUT the run id is BLUT_JOB_ID ({job_id}); id={id!r} is ignored")
        new = Run(
            sink=_StdoutSink(),
            id=job_id or id or new_uid(),
            dir=_env("BLUT_RUN_DIR") or (str(dir) if dir is not None else None),
            **meta,
        )
    else:
        root = Path(dir) if dir is not None else Path.cwd() / _STANDALONE_ROOT
        uid = id or new_uid()
        run_dir = root / uid
        exists = (run_dir / "track").is_dir()
        if resume == "must" and not exists:
            raise ValueError(f"resume='must' but {run_dir} holds no run")
        if resume == "never" and exists:
            raise ValueError(f"resume='never' but {run_dir} already holds a run")
        sink = _FileSink(run_dir / "track", 0, _env("BLUT_STAGE_NAME") or job_type or _STANDALONE_STAGE)
        last = sink.last_step() if exists else None
        step = last + 1 if last is not None else 0
        new = Run(sink=sink, id=uid, dir=str(run_dir), step=step, **meta)

    run = new
    if initial:
        new.config.update(initial)
    return new


def _active() -> Run:
    if run is None:
        raise RuntimeError("blut_sdk.track: call init() first")
    return run


def log(data: Mapping[str, Any], step: "int | None" = None, commit: bool = True) -> None:
    """`Run.log` on the module's run."""
    _active().log(data, step=step, commit=commit)


def define_metric(name: str, step_metric: "str | None" = None, **kwargs: Any) -> MetricDefinition:
    """`Run.define_metric` on the module's run."""
    return _active().define_metric(name, step_metric, **kwargs)


def identity(**fields: Any) -> None:
    """`Run.identity` on the module's run."""
    _active().identity(**fields)


def finish(exit_code: "int | None" = None, quiet: "bool | None" = None) -> None:
    """`Run.finish` on the module's run; nothing when no run is active."""
    if run is not None:
        run.finish(exit_code, quiet)


def __getattr__(attr: str) -> Any:
    # `wandb.config` and `wandb.summary` are the active run's.
    if attr in ("config", "summary"):
        return getattr(_active(), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {attr!r}")


@atexit.register
def _finish_at_exit() -> None:
    # A script that ends without finish() still prints its summary.
    if run is not None:
        try:
            run.finish()
        except Exception:
            pass
