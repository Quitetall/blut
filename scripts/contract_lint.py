#!/usr/bin/env python3
"""Trainer-contract v1 lint (CONTRACT.md, revision 1.2).

Two modes:
  --stream <file>   validate a recorded stdout stream line by line
  --source <file>   static REQUIRED/RECOMMENDED conformance check of a trainer script

Exit code: 0 = all REQUIRED checks pass (RECOMMENDED misses are reported as
deviations), 1 = a REQUIRED check failed, 2 = usage error.

The stream lint checks an emitter, so it is stricter than a reader: a reader
repairs a bare NaN token and passes an unknown `BLUT_` prefix through as plain
output (CONTRACT.md §9), and this lint fails both.

Stdlib only — this runs in both repos' CIs and on bare checkouts.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

CONTRACT_PREFIX = "BLUT_CONTRACT "
STATUS_PREFIX = "BLUT_STATUS "
METRIC_PREFIX = "BLUT_METRIC "
PARAMS_PREFIX = "BLUT_PARAMS "
SUMMARY_PREFIX = "BLUT_SUMMARY "
IDENTITY_PREFIX = "BLUT_IDENTITY "
ERROR_PREFIX = "BLUT_ERROR "
# CONTRACT.md §9: every prefix, each followed by one space.
PREFIXES = (
    CONTRACT_PREFIX,
    STATUS_PREFIX,
    METRIC_PREFIX,
    PARAMS_PREFIX,
    SUMMARY_PREFIX,
    IDENTITY_PREFIX,
    ERROR_PREFIX,
)
# The strings an emitter writes for a value that is not a finite number.
NON_FINITE = ("nan", "inf", "-inf")
# Keys of a metric line that say where it is; integers, never metrics.
COORDINATES = ("step", "epoch", "total")
# BLUT_IDENTITY keys and their types. `blut_job_id` is allowed and ignored:
# the engine knows the job.
IDENTITY_FIELDS: dict[str, type] = {
    "blut_job_id": str,
    "trainer_run_id": str,
    "git_sha": str,
    "config_fingerprint": str,
    "pccp_change_id": str,
    "attestation_ref": str,
    "checkpoint_sha256": list,
    "ledger_rows": list,
}

# kind -> {field: type}; types checked as isinstance tuples.
_NUM = (int, float)
KINDS: dict[str, dict[str, tuple]] = {
    "step": {"step": (int,), "total": (int,), "loss": _NUM, "lr": _NUM, "vram_mb": (int,)},
    "eval": {"step": (int,), "eval_loss": _NUM},
    "saved": {"path": (str,)},
    "done": {"final_loss": _NUM, "checkpoint_dir": (str,)},
    "failed": {"error": (str,)},
    "heartbeat": {},  # no required fields; optional ones typed below
}
TERMINAL = {"done", "failed"}
# Optional per-kind fields, type-checked when present.
OPTIONAL_FIELDS: dict[str, dict[str, tuple]] = {
    "heartbeat": {"phase": (str,), "vram_mb": (int,)},
}

ENVELOPE_REQUIRED = ["model", "opt", "config", "step", "rng"]
ENVELOPE_OPTIONAL = ["ema", "sched", "manifest_ref"]
# CONTRACT.md §4 v1 aliases: readers accept these; writers should emit canonical.
ENVELOPE_ALIASES = {
    "model": ["state_dict"],
    "opt": ["optimizer"],
    "config": ["training_config_hash"],
    "rng": ["rng_state"],
}


class Report:
    def __init__(self) -> None:
        self.required_failures: list[str] = []
        self.deviations: list[str] = []
        self.notes: list[str] = []

    def fail(self, msg: str) -> None:
        self.required_failures.append(msg)

    def deviate(self, msg: str) -> None:
        self.deviations.append(msg)

    def note(self, msg: str) -> None:
        self.notes.append(msg)

    def finish(self, subject: str) -> int:
        for n in self.notes:
            print(f"note      {subject}: {n}")
        for d in self.deviations:
            print(f"DEVIATION {subject}: {d}")
        for f in self.required_failures:
            print(f"REQUIRED-FAIL {subject}: {f}")
        verdict = "FAIL" if self.required_failures else "PASS"
        extra = f" ({len(self.deviations)} documented deviation(s))" if self.deviations else ""
        print(f"contract-lint: {verdict} {subject}{extra}")
        return 1 if self.required_failures else 0


def _reject_constant(token: str) -> None:
    # json.loads would read Python's bare NaN/Infinity/-Infinity; RFC 8259
    # forbids them and CONTRACT.md §9 wants a string.
    raise ValueError(f"bare {token} token (write the string 'nan', 'inf' or '-inf')")


def _parse_object(text: str) -> tuple[dict | None, str]:
    """A JSON object, or (None, why not)."""
    try:
        obj = json.loads(text, parse_constant=_reject_constant)
    except ValueError as e:
        return None, f"not JSON ({e})"
    if not isinstance(obj, dict):
        return None, "not a JSON object"
    return obj, ""


def _is_number(v: object) -> bool:
    return isinstance(v, _NUM) and not isinstance(v, bool)


def _is_metric_value(v: object) -> bool:
    return _is_number(v) or (isinstance(v, str) and v in NON_FINITE)


def _check_metric(r: Report, i: int, payload: dict) -> None:
    """CONTRACT.md §2 as revision 1.2 amends it: `kind` and `phase` are
    optional strings, `step`/`epoch`/`total` are integer coordinates, and every
    other value is a number or a non-finite string."""
    for key in ("kind", "phase"):
        if key in payload and not isinstance(payload[key], str):
            r.fail(f"line {i}: BLUT_METRIC {key!r} is not a string ({payload[key]!r})")
    for key in COORDINATES:
        if key in payload and (isinstance(payload[key], bool) or not isinstance(payload[key], int)):
            r.fail(f"line {i}: BLUT_METRIC coordinate {key!r} is not an integer ({payload[key]!r})")
    bad = sorted(
        k for k, v in payload.items()
        if k not in ("kind", "phase", *COORDINATES) and not _is_metric_value(v)
    )
    if bad:
        r.fail(f"line {i}: BLUT_METRIC non-numeric metric values {bad}")


def _check_identity(r: Report, i: int, payload: dict) -> None:
    for key, value in payload.items():
        expected = IDENTITY_FIELDS.get(key)
        if expected is None:
            r.deviate(f"line {i}: BLUT_IDENTITY key {key!r} is not in CONTRACT.md §9 (ignored)")
        elif not isinstance(value, expected) or (
            expected is list and not all(isinstance(x, str) for x in value)
        ):
            want = "a list of strings" if expected is list else "a string"
            r.fail(f"line {i}: BLUT_IDENTITY {key!r} is not {want} ({value!r})")


def lint_stream(path: Path) -> int:
    r = Report()
    lines = path.read_text().splitlines()
    saw_contract = False
    terminal_at: int | None = None
    control_lines = 0

    def control(i: int, obj: dict) -> None:
        nonlocal terminal_at, control_lines
        kind = obj.get("kind")
        if kind not in KINDS:
            r.fail(f"line {i}: unknown kind {kind!r}")
            return
        if terminal_at is not None:
            r.fail(f"line {i}: control line after terminal event (line {terminal_at})")
        control_lines += 1
        for field, types in KINDS[kind].items():
            v = obj.get(field)
            if isinstance(v, bool) or not isinstance(v, types):
                r.fail(f"line {i}: kind={kind} field {field!r} missing or mistyped ({v!r})")
        for field, types in OPTIONAL_FIELDS.get(kind, {}).items():
            if field in obj:
                v = obj[field]
                if isinstance(v, bool) or not isinstance(v, types):
                    r.fail(f"line {i}: kind={kind} optional field {field!r} mistyped ({v!r})")
        if kind in TERMINAL:
            terminal_at = i

    for i, line in enumerate(lines, 1):
        if not line.strip():
            continue
        if line.startswith("BLUT_"):
            prefix = next((p for p in PREFIXES if line.startswith(p)), None)
            if prefix is None:
                word = line.split(" ", 1)[0]
                r.fail(
                    f"line {i}: unknown prefix {word!r}; CONTRACT.md §9 has "
                    + ", ".join(p.strip() for p in PREFIXES)
                    + ", each followed by one space"
                )
                continue
            name = prefix.strip()
            text = line[len(prefix):]
            if prefix == CONTRACT_PREFIX:
                version = text.strip()
                if version != "1":
                    r.fail(f"line {i}: announced contract version {version!r}, expected '1'")
                if control_lines:
                    r.deviate(f"line {i}: BLUT_CONTRACT after control lines (should be first)")
                saw_contract = True
                continue
            payload, why = _parse_object(text)
            if payload is None:
                r.fail(f"line {i}: {name} payload is {why}")
                continue
            if prefix == STATUS_PREFIX:
                control(i, payload)
            elif prefix == METRIC_PREFIX:
                _check_metric(r, i, payload)
            elif prefix == SUMMARY_PREFIX:
                bad = sorted(k for k, v in payload.items() if not _is_metric_value(v))
                if bad:
                    r.fail(f"line {i}: BLUT_SUMMARY non-numeric values {bad}")
            elif prefix == IDENTITY_PREFIX:
                _check_identity(r, i, payload)
            # BLUT_PARAMS takes any object; BLUT_ERROR any object (ADR 0072 B3).
            continue
        # Control channel.
        obj, why = _parse_object(line)
        if obj is None:
            # Readers tolerate+log malformed lines; the *golden* stream must not have any.
            r.fail(f"line {i}: unparseable control line ({why})")
            continue
        control(i, obj)

    if not any(line.strip() for line in lines):
        r.fail("the stream is empty")
    elif control_lines == 0:
        r.note("no control lines (CONTRACT.md §9: a stream may carry only BLUT_* lines)")
    elif terminal_at is None:
        r.fail("stream has no terminal event (done|failed)")
    if not saw_contract:
        r.deviate("no BLUT_CONTRACT announcement line (v0-legacy stream)")
    return r.finish(str(path))


def lint_source(paths: list[Path]) -> int:
    """Static conformance check of a trainer MODULE SET (the entry script plus
    its checkpoint/resume companions — LamQuant splits the envelope across
    checkpoint_manager.py / durable_resume.py). Heuristic by design: it
    verifies the observable contract markers exist in the sources, not that
    the runtime behaves — the stream lint covers behavior."""
    r = Report()
    src = "\n".join(p.read_text() for p in paths)
    path = paths[0]

    def has(pattern: str) -> bool:
        return re.search(pattern, src) is not None

    # REQUIRED: emits kind-tagged control lines or the BLUT_METRIC channel.
    # blut_sdk.track prints the BLUT_* lines for its caller (CONTRACT.md §12).
    emits_control = has(r"[\"']kind[\"']\s*[:=]") and has(r"json\.dumps|dumps\(")
    emits_metric = METRIC_PREFIX.strip() in src or has(
        r"blut_sdk\.track|from\s+blut_sdk\s+import\s+[^\n]*\btrack\b"
    )
    if not (emits_control or emits_metric):
        r.fail("no status emission found (neither kind-tagged JSON nor BLUT_METRIC)")
    elif emits_control and not emits_metric:
        r.note("control channel only (no BLUT_METRIC observability lines)")
    elif emits_metric and not emits_control:
        r.note("BLUT_METRIC only (control channel presumably via runner wrapper)")

    # REQUIRED: a terminal failure path (failed event or non-zero exit on error).
    if not (has(r"[\"']failed[\"']") or has(r"sys\.exit\(") or has(r"raise SystemExit")):
        r.fail("no failure path found (no 'failed' event and no non-zero exit)")

    # REQUIRED: checkpoints carry model+opt+config+step (canonical or v1 alias).
    def envelope_key_present(key: str) -> tuple[bool, bool]:
        """(present, via_alias)"""
        if has(rf"[\"']{key}[\"']"):
            return True, False
        for alias in ENVELOPE_ALIASES.get(key, []):
            if has(rf"[\"']{re.escape(alias)}[\"']"):
                return True, True
        return False, False

    if has(r"torch\.save|\.save\("):
        for key in ("model", "opt", "config", "step"):
            present, via_alias = envelope_key_present(key)
            if not present:
                r.fail(f"checkpoint save present but envelope key {key!r} not found")
            elif via_alias:
                r.note(f"envelope key {key!r} satisfied via v1 alias")
    else:
        r.note("no checkpoint save found (eval-only trainer?)")

    # v1 REQUIRED (grandfathered as deviation for pre-contract trainers): rng in envelope.
    present, via_alias = envelope_key_present("rng")
    if not present:
        r.deviate("envelope missing 'rng' state (CONTRACT.md §4 v1 requirement)")
    elif via_alias:
        r.note("envelope key 'rng' satisfied via v1 alias")

    # RECOMMENDED markers.
    if not has(r"BLUT_CONTRACT"):
        r.deviate("no BLUT_CONTRACT announcement (RECOMMENDED)")
    if not has(r"heartbeat|HEARTBEAT"):
        r.deviate("no heartbeat emission (in-band kind or state.json heartbeat_unix)")
    if not has(r"os\.replace|\.tmp|rename"):
        r.deviate("checkpoint save may not be atomic (no tmp+rename pattern found)")

    return r.finish(str(path))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--stream", type=Path, help="recorded stdout stream to validate")
    g.add_argument(
        "--source",
        type=Path,
        nargs="+",
        help="trainer module set: entry script plus checkpoint/resume companions",
    )
    args = ap.parse_args()
    for target in [args.stream] if args.stream else args.source:
        if not target.is_file():
            print(f"contract-lint: no such file: {target}", file=sys.stderr)
            return 2
    return lint_stream(args.stream) if args.stream else lint_source(args.source)


if __name__ == "__main__":
    sys.exit(main())
