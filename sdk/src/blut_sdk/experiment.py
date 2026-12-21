# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Brian Lam
"""``blut_sdk.Experiment``: drive ``blut exp`` from Python (docs/EXPERIMENTS.md).

A thin client. Every method runs one ``blut exp … --json`` command and returns
the JSON it printed, parsed into plain dicts and lists. The SDK merges no
configs, computes no statistics and reads no ledger: the engine does all of
that, and the SDK only reports what it said. A field the engine adds later
shows up in the returned dict without an SDK release.

::

    from blut_sdk import Experiment, NotComparable

    exp = Experiment("digits")
    exp.arm_new("wide", hypothesis="a wider layer learns more", set={"width": 8})
    exp.submit(["wide"])
    exp.wait(["wide"], timeout=6 * 3600)
    try:
        print(exp.verdict("wide")["headline"]["line"])
    except NotComparable as err:
        print("not comparable:", err.stderr)

The binary is the ``binary`` argument, else ``$BLUT_BIN``, else ``blut``; a
cookbook binary such as ``lqt`` works the same way. Commands are run with an
argv list and a timeout, never through a shell, so a name with spaces or shell
characters reaches the engine as one argument.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

__all__ = [
    "Experiment",
    "ExperimentError",
    "NotComparable",
    "SubmitRefused",
    "WaitTimeout",
    "UNFINISHED_TRIAL_STATES",
]

#: Exit code of ``blut exp verdict`` when the two sides are not comparable
#: (docs/EXPERIMENTS.md, D7).
EXIT_NOT_COMPARABLE = 3

#: Trial states (``blut.exp-board/v1``) in which a trial has not ended yet.
#: ``wait`` returns once no trial it watches is in one of these. The list
#: names the unfinished states rather than the finished ones: a state a later
#: engine adds then ends a wait early and is reported verbatim, instead of
#: making ``wait`` run to its timeout. ``awaiting_approval`` and ``paused``
#: are here because the trial has not run; they need a person
#: (``blut exp approve`` or ``blut resume``), and a wait on them times out.
UNFINISHED_TRIAL_STATES = frozenset(
    {"awaiting_approval", "queued", "held", "paused", "running", "scoring"}
)

#: Seconds one command may take, unless a method is given its own timeout.
DEFAULT_TIMEOUT = 300.0


class ExperimentError(Exception):
    """A ``blut exp`` command failed, or printed something that is not JSON."""

    def __init__(
        self,
        message: str,
        *,
        argv: Sequence[str] = (),
        returncode: int | None = None,
        stdout: str = "",
        stderr: str = "",
        payload: Any = None,
    ) -> None:
        super().__init__(message)
        self.argv = list(argv)
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        #: The JSON the command printed before it failed, if any.
        self.payload = payload


class NotComparable(ExperimentError):
    """``blut exp verdict`` exited 3: the arm cannot be compared with the
    champion (another suite, policy or data). ``verdict`` holds the verdict
    the engine printed; its ``decision`` names the reasons."""

    @property
    def verdict(self) -> Any:
        return self.payload


class SubmitRefused(ExperimentError):
    """``blut exp submit`` refused some trials. ``report`` is its report; the
    trials it did queue are in ``report["queued"]`` and are running."""

    @property
    def report(self) -> Any:
        return self.payload


class WaitTimeout(ExperimentError):
    """``wait`` ran out of time. ``board`` is the last board it read, or None
    when no board could be read in time; ``unfinished`` lists the trials that
    had not ended, as ``(trial_id, state)``."""

    def __init__(self, message: str, *, board: Any, unfinished: list[tuple[str, str]]) -> None:
        super().__init__(message, payload=board)
        self.unfinished = unfinished

    @property
    def board(self) -> Any:
        return self.payload


def _binary(binary: str | os.PathLike[str] | None) -> str:
    if binary is not None:
        return os.fspath(binary)
    return os.environ.get("BLUT_BIN") or "blut"


def _first_json(text: str) -> tuple[Any, str]:
    """The JSON value at the start of ``text`` and what follows it.

    ``exp arm new --json`` prints its report and then, for a script arm, the
    preflight's lines, so stdout is not always one JSON document.
    """
    decoder = json.JSONDecoder()
    stripped = text.lstrip()
    value, end = decoder.raw_decode(stripped)
    return value, stripped[end:].strip()


def _preflight_lines(stderr: str) -> str:
    """The preflight's lines in ``stderr``: from ``preflight of …`` on, that
    line and its indented findings. ``exp arm new --json`` writes them to
    stderr since BLUT 0.4, so its stdout is the report alone."""
    lines: list[str] = []
    for line in stderr.splitlines():
        if line.startswith("preflight of "):
            lines.append(line)
        elif lines and line.startswith("  "):
            lines.append(line)
        elif lines:
            break
    return "\n".join(lines)


def _kv(values: Mapping[str, Any] | Iterable[str] | None) -> list[str]:
    """``{"lr": 0.1}`` or ``["lr=0.1"]`` as ``["lr=0.1"]``. Values that are not
    strings are written as JSON, so ``True`` is ``true`` and ``0.1`` is
    ``0.1``; the engine parses the right-hand side."""
    if values is None:
        return []
    if isinstance(values, Mapping):
        out = []
        for key, value in values.items():
            text = value if isinstance(value, str) else json.dumps(value)
            out.append(f"{key}={text}")
        return out
    if isinstance(values, str):
        return [values]
    return [str(v) for v in values]


class Experiment:
    """One experiment, driven through ``<binary> exp``.

    ``dir`` is the experiment's spec directory (the folder holding
    ``experiment.toml``). It is passed as ``--dir`` to the verbs that take it
    (``exp arm …``). The other verbs find the spec themselves
    (docs/EXPERIMENTS.md §4); when ``dir``'s folder is named after the
    experiment they are also given ``BLUT_EXP_DIR`` set to its parent, which
    finds the same folder. ``tenant`` is passed as ``--tenant`` when set.
    """

    def __init__(
        self,
        name: str,
        binary: str | os.PathLike[str] | None = None,
        dir: str | os.PathLike[str] | None = None,
        *,
        tenant: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        if not name:
            raise ValueError("an experiment needs a name")
        self.name = name
        self.binary = _binary(binary)
        self.dir = Path(dir) if dir is not None else None
        self.tenant = tenant
        self.timeout = timeout

    def __repr__(self) -> str:
        return f"Experiment({self.name!r}, binary={self.binary!r}, dir={self.dir!r})"

    # -- running commands ----------------------------------------------------

    def _env(self) -> dict[str, str] | None:
        if self.dir is None or self.dir.name != self.name:
            return None
        env = dict(os.environ)
        env["BLUT_EXP_DIR"] = os.fspath(self.dir.parent)
        return env

    def _tenant_args(self) -> list[str]:
        return ["--tenant", self.tenant] if self.tenant is not None else []

    def _run(
        self, args: list[str], *, timeout: float | None
    ) -> subprocess.CompletedProcess[str]:
        argv = [self.binary, "exp", *args]
        limit = self.timeout if timeout is None else timeout
        try:
            return subprocess.run(
                argv,
                capture_output=True,
                text=True,
                timeout=limit,
                check=False,
                shell=False,
                env=self._env(),
            )
        except FileNotFoundError as exc:
            raise ExperimentError(
                f"'{self.binary}' was not found; blut_sdk.Experiment runs the blut "
                "CLI, so install blut (or a cookbook binary such as lqt), put it "
                "on PATH, or pass binary= or set $BLUT_BIN",
                argv=argv,
            ) from exc

    def _json(
        self,
        args: list[str],
        *,
        timeout: float | None,
        ok: Iterable[int] = (0,),
    ) -> tuple[Any, subprocess.CompletedProcess[str], str]:
        """Run ``args``, parse its stdout's JSON, and raise unless it exited
        with a code in ``ok``. Returns the value, the process and any text
        printed after the JSON."""
        argv = [self.binary, "exp", *args]
        try:
            proc = self._run(args, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            limit = self.timeout if timeout is None else timeout
            raise ExperimentError(
                f"'{' '.join(argv)}' did not finish within {limit}s", argv=argv
            ) from exc
        try:
            value, rest = _first_json(proc.stdout)
        except ValueError:
            value, rest = None, proc.stdout
        if proc.returncode not in tuple(ok):
            raise ExperimentError(
                f"'{' '.join(argv)}' exited {proc.returncode}: "
                f"{proc.stderr.strip() or proc.stdout.strip()}",
                argv=argv,
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                payload=value,
            )
        if value is None:
            raise ExperimentError(
                f"'{' '.join(argv)}' printed no JSON: {proc.stdout[:400]!r}",
                argv=argv,
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
            )
        return value, proc, rest

    # -- verbs ---------------------------------------------------------------

    def arm_new(
        self,
        arm: str,
        *,
        hypothesis: str,
        from_: str | None = None,
        set: Mapping[str, Any] | Iterable[str] | None = None,
        overrides: Iterable[str] | None = None,
        seeds: int | Sequence[int] | None = None,
        tags: Iterable[str] | None = None,
        author: str | None = None,
        agent: str | None = None,
        control: bool = False,
        revive: str | None = None,
        script: str | os.PathLike[str] | None = None,
        command: Sequence[str] | None = None,
        resolve: bool = False,
        dry_run: bool = False,
        no_gpu: bool = False,
        run_secs: int | None = None,
        no_preflight: bool = False,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """``exp arm new``: make an arm, or with ``dry_run`` check it and
        write nothing. Returns the ``blut.arm-new/v1`` report, whose
        ``resolved`` is the ``blut.arm-resolved/v1`` arm. A script arm's
        preflight lines, when the engine printed any, are in the report under
        ``"_preflight_output"``.

        ``set`` takes a mapping or ``k=v`` strings; ``overrides`` takes
        ``+k=v`` and ``~k``. ``seeds`` is a count or a list of seeds.
        ``script`` and ``command`` (a program and its arguments) make a script
        arm and exclude each other, which the engine checks.
        """
        args = ["arm", "new", self.name, arm, "--hypothesis", hypothesis]
        if self.dir is not None:
            args += ["--dir", os.fspath(self.dir)]
        args += self._tenant_args()
        if from_ is not None:
            args += ["--from", from_]
        for item in _kv(set):
            args += ["--set", item]
        for item in overrides or ():
            args += ["--override", item]
        if isinstance(seeds, bool):
            raise TypeError("seeds is a count or a list of seeds, not a bool")
        if isinstance(seeds, int):
            args += ["--seeds", str(seeds)]
        elif seeds is not None:
            args += ["--seed-list", ",".join(str(int(s)) for s in seeds)]
        for tag in tags or ():
            args += ["--tag", tag]
        if author is not None:
            args += ["--author", author]
        if agent is not None:
            args += ["--agent", agent]
        if control:
            args.append("--control")
        if revive is not None:
            args += ["--revive", revive]
        if script is not None:
            args += ["--script", os.fspath(script)]
        if resolve:
            args.append("--resolve")
        if dry_run:
            args.append("--dry-run")
        if no_gpu:
            args.append("--no-gpu")
        if run_secs is not None:
            args += ["--run-secs", str(int(run_secs))]
        if no_preflight:
            args.append("--no-preflight")
        args.append("--json")
        if command:
            args += ["--", *command]
        report, proc, rest = self._json(args, timeout=timeout)
        rest = rest or _preflight_lines(proc.stderr or "")
        if rest and isinstance(report, dict):
            report["_preflight_output"] = rest
        return report

    def submit(
        self,
        arms: str | Iterable[str],
        *,
        seeds: int | None = None,
        rerun: bool = False,
        reason: str | None = None,
        no_preflight: bool = False,
        foreground: bool = False,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """``exp submit``: queue the arms' trials and start their drivers.
        Returns the report (``queued``, ``awaiting_approval``,
        ``skipped_done``, ``skipped_live``, ``refused``; empty lists are
        left out, as the engine prints them). Raises :class:`SubmitRefused`
        when any trial was refused; the others were still queued.

        It never follows the trials (``--no-follow``); use :meth:`wait`.
        ``foreground`` drives them in the ``blut`` process, one at a time, so
        give it a ``timeout`` long enough to train them.
        """
        names = [arms] if isinstance(arms, str) else list(arms)
        if not names:
            raise ValueError("submit needs at least one arm")
        args = ["submit", self.name, *names]
        args += self._tenant_args()
        if seeds is not None:
            args += ["--seeds", str(int(seeds))]
        if rerun:
            args.append("--rerun")
        if reason is not None:
            args += ["--reason", reason]
        if no_preflight:
            args.append("--no-preflight")
        if foreground:
            args.append("--foreground")
        args += ["--no-follow", "--json"]
        try:
            report, _, _ = self._json(args, timeout=timeout)
        except ExperimentError as err:
            if (
                err.returncode == 1
                and isinstance(err.payload, dict)
                and err.payload.get("refused")
            ):
                raise SubmitRefused(
                    str(err),
                    argv=err.argv,
                    returncode=err.returncode,
                    stdout=err.stdout,
                    stderr=err.stderr,
                    payload=err.payload,
                ) from None
            raise
        return report

    def board(self, *, all_revisions: bool = False, timeout: float | None = None) -> dict[str, Any]:
        """``exp board --json``: the experiment, its champion, its arms with
        their trials and verdicts, and its budget (``blut.exp-board/v1``)."""
        args = ["board", self.name, *self._tenant_args()]
        if all_revisions:
            args.append("--all-revisions")
        args.append("--json")
        board, _, _ = self._json(args, timeout=timeout)
        return board

    def wait(
        self,
        arms: str | Iterable[str] | None = None,
        *,
        timeout: float = 3600.0,
        interval: float = 5.0,
    ) -> dict[str, Any]:
        """Poll :meth:`board` until no trial of ``arms`` (default: every arm)
        is unfinished (:data:`UNFINISHED_TRIAL_STATES`), and return that
        board. Raises :class:`WaitTimeout` after ``timeout`` seconds, and
        :class:`ExperimentError` at once for an arm that is not on the board.
        """
        names = None if arms is None else ([arms] if isinstance(arms, str) else list(arms))
        deadline = time.monotonic() + timeout
        board: Any = None
        while True:
            remaining = deadline - time.monotonic()
            try:
                board = self.board(timeout=min(self.timeout, max(remaining, 1.0)))
            except ExperimentError:
                if time.monotonic() < deadline:
                    raise
                board = None
                unfinished: list[tuple[str, str]] = []
            else:
                unfinished = self._unfinished(board, names)
                if not unfinished:
                    return board
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                listed = ", ".join(f"{t} {s}" for t, s in unfinished) or "no board read"
                raise WaitTimeout(
                    f"experiment {self.name}: trials still unfinished after "
                    f"{timeout}s: {listed}",
                    board=board,
                    unfinished=unfinished,
                )
            time.sleep(min(interval, remaining))

    def _unfinished(self, board: Any, names: list[str] | None) -> list[tuple[str, str]]:
        rows = board.get("arms", []) if isinstance(board, dict) else []
        if names is not None:
            present = {row.get("arm") for row in rows}
            missing = [n for n in names if n not in present]
            if missing:
                raise ExperimentError(
                    f"experiment {self.name} has no arm {', '.join(missing)} on its board",
                    payload=board,
                )
            rows = [row for row in rows if row.get("arm") in names]
        return [
            (trial.get("trial_id", "?"), trial.get("state", "?"))
            for row in rows
            for trial in row.get("trials", [])
            if trial.get("state") in UNFINISHED_TRIAL_STATES
        ]

    def verdict(
        self, arm: str, *, recompute: bool = False, timeout: float | None = None
    ) -> dict[str, Any]:
        """``exp verdict --json``: the arm's newest recorded verdict
        (``blut.exp-verdict/v1`` with its ``headline``), or what the evidence
        says now when none is recorded. With ``recompute`` it is the
        engine's recomputation report, and a difference raises
        :class:`ExperimentError` (exit 1).

        Raises :class:`NotComparable` when the engine exits 3; its
        ``verdict`` is the verdict it printed.
        """
        args = ["verdict", self.name, arm, *self._tenant_args()]
        if recompute:
            args.append("--recompute")
        args.append("--json")
        try:
            value, _, _ = self._json(args, timeout=timeout)
        except ExperimentError as err:
            if err.returncode == EXIT_NOT_COMPARABLE:
                raise NotComparable(
                    f"arm {arm} of {self.name} is not comparable with the champion: "
                    f"{err.stderr.strip()}",
                    argv=err.argv,
                    returncode=err.returncode,
                    stdout=err.stdout,
                    stderr=err.stderr,
                    payload=err.payload,
                ) from None
            raise
        return value

    def use(
        self, arm: str | None = None, *, seed: int | None = None, timeout: float | None = None
    ) -> dict[str, Any]:
        """``exp use --json``: how to use the arm's model (its first seed, or
        ``seed``), or the champion's without an arm: its model URI, path,
        hash and status, and for a script arm its code."""
        if seed is not None and arm is None:
            raise ValueError("seed needs an arm")
        args = ["use", self.name]
        if arm is not None:
            args.append(arm)
        if seed is not None:
            args += ["--seed", str(int(seed))]
        args += self._tenant_args()
        args.append("--json")
        value, _, _ = self._json(args, timeout=timeout)
        return value
