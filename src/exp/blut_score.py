# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Brian Lam
"""BLUT's scoring helper: score one model with a suite's `score()`.

BLUT writes this file into a scoring node's copy of the suite as
`.blut/blut_score.py` and runs it with the interpreter of the model's own
environment. It is never installed and nothing imports it. It uses the
standard library alone and runs on Python 3.10 or newer.

    python blut_score.py --score score.py:score --suite DIR [--suite-path P ...]
        --loader train.py:load_model --code DIR [--code-path P ...]
        --model PATH --out FILE [--max-items N] [--args JSON] [--allow DIR ...]

The suite supplies the scoring and the arm supplies the loader:

1. The suite's import folders go first on sys.path, and the suite's file is
   loaded by its path under a private module name.
2. The arm's import folders go next, and the loader's file is loaded by its path
   under another private name. Two arms that both have a `train.py` never meet.
3. `model = loader(MODEL)`. When torch is loaded and sees a CUDA device, the
   model is moved there. Then `score(model, device)`, or
   `score(model, device, **ARGS)`.
4. `score()` yields `(item id, {metric: number})`, or returns a dictionary of
   whole-set numbers. One JSON line per item, `{"id": ..., "scores": {...}}`,
   or one line without an id, goes to FILE. `--max-items` stops the iteration;
   `BLUT_SMOKE=1` tells a `score()` that computes everything first that it may
   stop early. BLUT computes means and digests from these lines.

The suite is never scored with the arm's code:

- An import made by a suite file that resolves into the arm's code stops the run:
  the file belongs in the suite (`[suite] files`).
- An import made by an arm file that resolves to a suite file of the same
  relative path as one of the arm's own, with other bytes, stops the run.
- At the end every module loaded while scoring must come from the suite's copy,
  the arm's copy, the interpreter's own folders or a folder `--allow` names.
  Anything else is a live file nobody hashed.

Exit codes: 2 usage, 3 the loader failed, 4 the scorer failed, 5 the scores are
not usable, 6 an import crossed the boundary.
"""

import argparse
import builtins
import importlib
import importlib.util
import json
import math
import numbers
import os
import sys
import sysconfig
import traceback

EXIT_LOADER = 3
EXIT_SCORER = 4
EXIT_OUTPUT = 5
EXIT_BOUNDARY = 6

HELPER = os.path.realpath(os.path.abspath(__file__))

_loaded = [0]


class Failed(Exception):
    """The run stops with `code` and `message`."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


class Usage(Exception):
    """A command line this helper cannot use: exit 2."""


class Crossed(BaseException):
    """An import crossed the boundary between the suite and the arm. A
    BaseException, so that a bare `except Exception` in user code does not hide
    it; it is also recorded, so that no `except` can."""


def _inside(folder, path):
    """Whether `path` is `folder` or lies under it. Both are real paths."""
    return path == folder or path.startswith(folder.rstrip(os.sep) + os.sep)


def _real(path):
    return os.path.realpath(os.path.abspath(path))


def _module_file(module):
    path = getattr(module, "__file__", None)
    if not isinstance(path, str) or not path:
        return None
    return _real(path)


def _split(ref, flag):
    file, sep, func = ref.rpartition(":")
    if not sep or not file.endswith(".py") or not func.isidentifier():
        raise Usage(f"{flag} {ref!r} is not file.py:function")
    return file, func


def _parser():
    p = argparse.ArgumentParser(prog="blut_score.py", description="Score one model.")
    p.add_argument("--score", required=True, help="the suite's file.py:function")
    p.add_argument("--suite", required=True, help="the suite's copy")
    p.add_argument("--suite-path", action="extend", nargs="+", default=[],
                   help="import folders of the suite, relative to its copy")
    p.add_argument("--loader", required=True, help="the arm's file.py:function")
    p.add_argument("--code", required=True, help="the arm's copy")
    p.add_argument("--code-path", action="extend", nargs="+", default=[],
                   help="import folders of the arm, relative to its copy")
    p.add_argument("--model", required=True, help="what the loader is given")
    p.add_argument("--out", required=True, help="the items file to write")
    p.add_argument("--max-items", type=int, default=None)
    p.add_argument("--args", default=None, help="keyword arguments of score(), as JSON")
    p.add_argument("--allow", action="extend", nargs="+", default=[],
                   help="folders an allowed editable package lives in")
    return p


class _Run:
    """One scoring run. `restore()` undoes what it did to the process."""

    def __init__(self, a):
        self.a = a
        self.suite = _real(a.suite)
        self.code = _real(a.code)
        self.suite_paths = [_real(os.path.join(self.suite, p)) for p in (a.suite_path or ["."])]
        self.code_paths = [_real(os.path.join(self.code, p)) for p in (a.code_path or ["."])]
        self.allowed = [_real(p) for p in a.allow]
        self.crossings = []
        self.score_file, self.score_func = _split(a.score, "--score")
        self.loader_file, self.loader_func = _split(a.loader, "--loader")
        self.kwargs = None
        if a.args:
            try:
                self.kwargs = json.loads(a.args)
            except ValueError as error:
                raise Usage(f"--args is not JSON: {error}")
            if not isinstance(self.kwargs, dict):
                raise Usage("--args is not a JSON object")
        self.saved = None

    # ── the process ──────────────────────────────────────────────────

    def install(self):
        self.saved = (
            list(sys.path),
            builtins.__import__,
            importlib.import_module,
            set(sys.modules),
            os.getcwd(),
        )
        helper_dir = os.path.dirname(HELPER)
        rest = [p for p in sys.path if _real(p or ".") != helper_dir]
        first = self.suite_paths + self.code_paths
        sys.path[:] = first + [p for p in rest if _real(p or ".") not in first]
        os.chdir(self.suite)
        original_import = builtins.__import__
        original_import_module = importlib.import_module
        run = self

        def blut_import(name, globals=None, locals=None, fromlist=(), level=0):
            module = original_import(name, globals, locals, fromlist, level)
            run.check(globals, name, module, fromlist, level)
            return module

        def blut_import_module(name, package=None):
            module = original_import_module(name, package)
            caller = sys._getframe(1).f_globals
            run.check(caller, name, module, (), 0)
            return module

        builtins.__import__ = blut_import
        importlib.import_module = blut_import_module

    def restore(self):
        if self.saved is None:
            return
        path, imp, imp_module, modules, cwd = self.saved
        builtins.__import__ = imp
        importlib.import_module = imp_module
        sys.path[:] = path
        os.chdir(cwd)
        for name in list(sys.modules):
            if name in modules:
                continue
            file = _module_file(sys.modules[name])
            if name.startswith("_blut_") or (
                file and (_inside(self.suite, file) or _inside(self.code, file))
            ):
                del sys.modules[name]
        self.saved = None

    # ── the boundary ─────────────────────────────────────────────────

    def side(self, file):
        if file is None or file == HELPER:
            return None
        if _inside(self.suite, file):
            return "suite"
        if _inside(self.code, file):
            return "arm"
        return None

    def rel(self, file):
        for base in (self.suite, self.code):
            if _inside(base, file):
                return os.path.relpath(file, base).replace(os.sep, "/")
        return file

    def check(self, globals, name, module, fromlist, level):
        importer = None
        if isinstance(globals, dict):
            importer = globals.get("__file__")
            importer = _real(importer) if isinstance(importer, str) else None
        side = self.side(importer)
        if side is None:
            return
        targets = []
        if fromlist:
            targets.append((name, module))
            base = getattr(module, "__name__", "")
            for item in fromlist:
                if item != "*":
                    sub = sys.modules.get(f"{base}.{item}")
                    if sub is not None:
                        targets.append((f"{base}.{item}", sub))
        elif level == 0:
            targets.append((name, sys.modules.get(name, module)))
        else:
            targets.append((name, module))
        for shown, target in targets:
            file = _module_file(target)
            if file is None:
                continue
            message = None
            if side == "suite" and _inside(self.code, file):
                message = (
                    f"{self.rel(importer)} imports {shown}, which is not part of the suite. "
                    f'Add it: [suite] files = ["{self.rel(file)}"]'
                )
            elif side == "arm" and _inside(self.suite, file) and file != HELPER:
                rel = self.rel(file)
                own = os.path.join(self.code, rel)
                if os.path.isfile(own) and _read(own) != _read(file):
                    message = (
                        f"the suite and the arm both have {rel} with different contents; "
                        "rename one"
                    )
            if message is not None:
                if message not in self.crossings:
                    self.crossings.append(message)
                raise Crossed(message)

    def stop_if_crossed(self):
        if self.crossings:
            raise Failed(EXIT_BOUNDARY, self.crossings[0])

    def unhashed(self):
        """Modules loaded while scoring whose file nobody hashed."""
        roots = [self.suite, self.code] + self.allowed
        for key in ("prefix", "exec_prefix", "base_prefix", "base_exec_prefix"):
            value = getattr(sys, key, None)
            if value:
                roots.append(_real(value))
        for value in sysconfig.get_paths().values():
            roots.append(_real(value))
        before = self.saved[3]
        found = []
        for name, module in list(sys.modules.items()):
            if name in before:
                continue
            file = _module_file(module)
            if file is None or any(_inside(root, file) for root in roots):
                continue
            found.append((name, file))
        return found

    # ── loading and scoring ──────────────────────────────────────────

    def load(self, base, rel, prefix, code, what):
        path = os.path.join(base, rel)
        if not os.path.isfile(path):
            raise Failed(code, f"{rel} is not in {what} ({base})")
        _loaded[0] += 1
        stem = "".join(c if c.isalnum() else "_" for c in rel[:-3])
        name = f"_blut_{prefix}_{_loaded[0]}_{stem}"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    def failure(self, code, headline, error):
        if isinstance(error, Crossed) or self.crossings:
            self.stop_if_crossed()
        frames = [
            f for f in traceback.extract_tb(error.__traceback__) if _real(f.filename) != HELPER
        ]
        lines = [headline]
        for f in frames:
            lines.append(f'  File "{self.rel(_real(f.filename))}", line {f.lineno}, in {f.name}')
            if f.line:
                lines.append(f"    {f.line.strip()}")
        lines.extend(
            line.rstrip("\n") for line in traceback.format_exception_only(type(error), error)
        )
        return Failed(code, "\n".join(lines))

    def go(self):
        self.install()
        try:
            suite = self.load(self.suite, self.score_file, "suite", EXIT_SCORER, "the suite")
        except Failed:
            raise
        except (Exception, Crossed) as error:
            raise self.failure(EXIT_SCORER, f"{self.score_file} failed to load", error)
        score = getattr(suite, self.score_func, None)
        if not callable(score):
            raise Failed(EXIT_SCORER, f"{self.score_file} has no function {self.score_func}()")

        try:
            arm = self.load(self.code, self.loader_file, "arm", EXIT_LOADER, "the arm's code")
        except Failed:
            raise
        except (Exception, Crossed) as error:
            raise self.failure(EXIT_LOADER, f"your {self.loader_file} failed to load", error)
        loader = getattr(arm, self.loader_func, None)
        if not callable(loader):
            raise Failed(
                EXIT_LOADER,
                f"your {self.loader_file} has no function {self.loader_func}(path) that loads "
                "the model",
            )
        try:
            model = loader(self.a.model)
        except (Exception, Crossed) as error:
            raise self.failure(
                EXIT_LOADER, f"your {self.loader_func}() in {self.loader_file} failed", error
            )
        self.stop_if_crossed()

        model, device = _to_device(model)
        try:
            if self.kwargs:
                result = score(model, device, **self.kwargs)
            else:
                result = score(model, device)
            lines = self.collect(result)
        except Failed:
            raise
        except (Exception, Crossed) as error:
            raise self.failure(
                EXIT_SCORER, f"{self.score_func}() in {self.score_file} failed", error
            )
        self.stop_if_crossed()
        found = self.unhashed()
        if found:
            name, file = found[0]
            raise Failed(
                EXIT_BOUNDARY,
                f"{name} was loaded from {file}, which is not in the suite, the arm's code or "
                "the environment: a live file nobody hashed. Put it in the project, or install "
                "it normally",
            )
        _write(self.a.out, lines)
        return 0

    def collect(self, result):
        """The lines to write, from what score() gave."""
        where = f"{self.score_func}() in {self.score_file}"
        if isinstance(result, dict):
            if not result:
                raise Failed(EXIT_OUTPUT, f"{where} returned an empty dictionary")
            return [{"scores": _scores(result, where, "the whole set")}]
        try:
            items = iter(result)
        except TypeError:
            raise Failed(
                EXIT_OUTPUT,
                f"{where} returned {type(result).__name__}; yield (item id, {{metric: number}}) "
                "or return {metric: number}",
            )
        lines, seen = [], set()
        limit = self.a.max_items
        try:
            for entry in items:
                if limit is not None and len(lines) >= limit:
                    break
                if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                    raise Failed(
                        EXIT_OUTPUT,
                        f"{where} yielded {entry!r}; yield (item id, {{metric: number}})",
                    )
                key, scores = entry
                if isinstance(key, bool) or not isinstance(key, (str, int)):
                    raise Failed(
                        EXIT_OUTPUT, f"{where} yielded the item id {key!r}; use text or a whole number"
                    )
                key = str(key)
                if key in seen:
                    raise Failed(EXIT_OUTPUT, f"{where} yielded item {key} twice")
                seen.add(key)
                lines.append({"id": key, "scores": _scores(scores, where, f"item {key}")})
                if limit is not None and len(lines) >= limit:
                    break
        finally:
            close = getattr(items, "close", None)
            if callable(close):
                close()
        if not lines:
            raise Failed(EXIT_OUTPUT, f"{where} yielded no items")
        return lines


def _read(path):
    with open(path, "rb") as handle:
        return handle.read()


def _scores(scores, where, what):
    if not isinstance(scores, dict) or not scores:
        raise Failed(
            EXIT_OUTPUT, f"{where} gave {scores!r} for {what}; give a dictionary {{metric: number}}"
        )
    out = {}
    for metric, value in scores.items():
        if not isinstance(metric, str):
            raise Failed(EXIT_OUTPUT, f"{where} gave the metric name {metric!r} for {what}")
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            hint = "; call .item() on a tensor" if hasattr(value, "item") else ""
            raise Failed(
                EXIT_OUTPUT,
                f"{where} gave {metric} = {value!r} for {what}, which is not a number{hint}",
            )
        value = float(value)
        if math.isinf(value):
            raise Failed(EXIT_OUTPUT, f"{where} gave {metric} = {value} for {what}")
        out[metric] = value
    return out


def _to_device(model):
    """The model on a CUDA device when torch is loaded and sees one."""
    torch = sys.modules.get("torch")
    try:
        cuda = torch is not None and bool(torch.cuda.is_available())
    except Exception:
        cuda = False
    if not cuda:
        return model, "cpu"
    move = getattr(model, "to", None)
    if callable(move):
        moved = move("cuda")
        if moved is not None:
            model = moved
    return model, "cuda"


def _write(path, lines):
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    temp = path + ".part"
    try:
        with open(temp, "w", encoding="utf-8") as handle:
            for line in lines:
                handle.write(json.dumps(line, sort_keys=True, separators=(",", ":")))
                handle.write("\n")
        os.replace(temp, path)
    except OSError as error:
        raise Failed(EXIT_OUTPUT, f"cannot write {path}: {error}")


def main(argv=None):
    parser = _parser()
    a = parser.parse_args(argv)
    if a.max_items is not None and a.max_items < 1:
        parser.error("--max-items must be at least 1")
    try:
        run = _Run(a)
    except Usage as usage:
        parser.error(str(usage))
    try:
        return run.go()
    except Failed as failed:
        sys.stderr.write(f"blut_score: {failed.message}\n")
        return failed.code
    except Crossed as crossed:
        sys.stderr.write(f"blut_score: {crossed}\n")
        return EXIT_BOUNDARY
    finally:
        run.restore()


if __name__ == "__main__":
    sys.exit(main())
