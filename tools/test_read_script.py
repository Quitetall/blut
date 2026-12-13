#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Brian Lam
"""Tests for src/snapshot/read_script.py, the reader that BLUT runs on a
script's text without running it (docs/EXPERIMENTS.md, SA-snapshot).

Run from tools/: python -m unittest -v test_read_script
"""

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
READER = os.path.join(HERE, "..", "src", "snapshot", "read_script.py")
DIGITS = os.path.join(HERE, "..", "tests", "fixtures", "snapshot", "digits")


def run_reader(*args):
    """Run the reader exactly as BLUT does: `python -I -c <source>`, from an
    empty folder."""
    with open(READER, encoding="utf-8") as handle:
        source = handle.read()
    with tempfile.TemporaryDirectory() as cwd:
        out = subprocess.run(
            [sys.executable, "-I", "-c", source, *args],
            cwd=cwd, capture_output=True, text=True, timeout=60, check=True,
            env={"PATH": os.environ.get("PATH", "")},
        )
    return json.loads(out.stdout)


def write(root, rel, text):
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(textwrap.dedent(text))
    return path


def by_name(facts):
    return {arg["name"]: arg for arg in facts["args"]}


class ReadTrainScript(unittest.TestCase):
    def test_design_train_py(self):
        facts = run_reader("read", os.path.join(DIGITS, "train.py"))
        args = by_name(facts)
        self.assertEqual(args["lr"]["type"], "float")
        self.assertEqual(args["lr"]["default"], 0.001)
        self.assertEqual(args["width"]["type"], "int")
        self.assertEqual(args["width"]["default"], 128)
        self.assertEqual(args["steps"]["default"], 3000)
        # The data default names an existing file: a path argument.
        self.assertEqual(args["data"]["path"], "data/train.npz")
        self.assertNotIn("path", args["out"])
        self.assertIn("--seed", facts["flags"])
        self.assertIn("--out", facts["flags"])
        self.assertIn("load_model", facts["functions"])
        self.assertTrue(facts["main_guard"])
        self.assertTrue(facts["mentions_seed"])
        self.assertEqual(facts["unreadable"], [])
        self.assertEqual(facts["fetches"], [])

    def test_score_py_names_its_test_data(self):
        facts = run_reader("read", os.path.join(DIGITS, "score.py"))
        self.assertEqual(facts["path_literals"], ["data/test.npz"])
        self.assertEqual(facts["functions"], ["score"])


class ReadArgumentKinds(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_bool_list_and_unreadable(self):
        path = write(self.root, "kinds.py", """\
            import argparse
            p = argparse.ArgumentParser()
            p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
            p.add_argument("--no-ema", dest="ema", action="store_false")
            p.add_argument("--fast", action="store_true")
            p.add_argument("--layers", type=int, nargs="+", default=[2, 3])
            p.add_argument("--pair", type=float, nargs=2, default=[0.1, 0.2])
            p.add_argument("--opt", choices=["adam", "sgd"], default="adam")
            p.add_argument("--tag", action="append")
            p.add_argument("--verbose", "-v", action="count", default=0)
            p.add_argument("input")
            p.add_argument("--when", default=compute())
            p.add_argument("--maybe", type=int, nargs="?", default=None)
            """)
        facts = run_reader("read", path)
        args = by_name(facts)
        self.assertEqual(args["amp"]["type"], "bool")
        self.assertEqual(args["amp"]["default"], True)
        self.assertEqual(args["amp"]["off"], "--no-amp")
        self.assertEqual(args["ema"]["type"], "bool")
        self.assertEqual(args["ema"]["default"], True)
        self.assertEqual(args["ema"]["off"], "--no-ema")
        self.assertEqual(args["fast"]["type"], "bool")
        self.assertEqual(args["fast"]["default"], False)
        self.assertNotIn("off", args["fast"])
        self.assertEqual(args["layers"]["type"], "list")
        self.assertEqual(args["layers"]["default"], [2, 3])
        self.assertEqual(args["pair"]["type"], "list")
        self.assertEqual(args["opt"]["choices"], ["adam", "sgd"])
        self.assertEqual(args["maybe"]["type"], "int")
        self.assertIsNone(args["maybe"]["default"])
        for name in ("tag", "verbose", "input", "when"):
            self.assertNotIn(name, args)
        text = "\n".join(facts["unreadable"])
        self.assertIn("line 9: --tag: action append", text)
        self.assertIn("--verbose: action count", text)
        self.assertIn("positional argument input", text)
        self.assertIn("--when: default is computed", text)

    def test_fetches_and_path_literals(self):
        write(self.root, "weights/base.pt", "x")
        path = write(self.root, "fetch.py", """\
            from datasets import load_dataset
            from torchvision import datasets
            ds = load_dataset("mnist")
            m = AutoModel.from_pretrained("bert-base-uncased")
            t = datasets.MNIST("/tmp/never", download=True)
            w = "weights/base.pt"
            gone = "weights/missing.pt"
            """)
        facts = run_reader("read", path)
        self.assertEqual(facts["fetches"], [
            "line 3: load_dataset('mnist')",
            "line 4: from_pretrained('bert-base-uncased')",
            "line 5: MNIST('/tmp/never')",
        ])
        self.assertEqual(facts["path_literals"], ["weights/base.pt"])
        self.assertFalse(facts["main_guard"])
        self.assertFalse(facts["mentions_seed"])

    def test_save_calls_name_their_paths(self):
        path = write(self.root, "saves.py", """\
            import torch
            torch.save(net.state_dict(), "runs/last.pt")
            model.save_pretrained(save_directory="hf/out")
            torch.save(net, out / "model.pt")
            torch.save(net, "runs/last.pt")
            """)
        facts = run_reader("read", path)
        self.assertEqual(facts["saves"], ["runs/last.pt", "hf/out"])

    def test_reading_runs_nothing(self):
        marker = os.path.join(self.root, "marker")
        write(self.root, "sidefx.py", "x")
        path = write(self.root, "evil.py", """\
            import sidefx
            open(%r, "w").write("ran")
            import argparse
            argparse.ArgumentParser().add_argument("--x", type=int, default=open(%r, "w"))
            """ % (marker, marker))
        facts = run_reader("read", path)
        self.assertFalse(os.path.exists(marker))
        self.assertIn("--x: default is computed", "\n".join(facts["unreadable"]))
        closure = run_reader("closure", self.root, "evil.py", ".")
        self.assertEqual(closure, ["evil.py", "sidefx.py"])
        self.assertFalse(os.path.exists(marker))


class ImportClosure(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = os.path.realpath(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_followed_and_not(self):
        r = self.root
        write(r, "main.py", """\
            import helper
            import numpy
            from . import sibling

            def later():
                from pkg.inner import thing
                return thing

            if __name__ == "__main__":
                import cli_only
            """)
        write(r, "helper.py", "import pkgx\n")
        write(r, "sibling.py", "")
        write(r, "pkg/__init__.py", "")
        write(r, "pkg/inner/__init__.py", "from .deep import thing\n")
        write(r, "pkg/inner/deep.py", "thing = 1\n")
        write(r, "cli_only.py", "")
        write(r, "libs/x/src/pkgx/__init__.py", "from . import _native\n")
        write(r, "libs/x/src/pkgx/_native.abi3.so", "")
        write(r, ".venv/lib/python3.12/site-packages/numpy/__init__.py", "")
        closure = run_reader("closure", r, "main.py", ".", "libs/x/src")
        self.assertEqual(closure, [
            "helper.py",
            "libs/x/src/pkgx/__init__.py",
            "libs/x/src/pkgx/_native.abi3.so",
            "main.py",
            "pkg/__init__.py",
            "pkg/inner/__init__.py",
            "pkg/inner/deep.py",
            "sibling.py",
        ])
        # Without the editable root the package is not found in the project.
        closure = run_reader("closure", r, "main.py", ".")
        self.assertNotIn("libs/x/src/pkgx/__init__.py", closure)

    def test_design_score_py_is_alone(self):
        closure = run_reader("closure", DIGITS, "score.py", ".")
        self.assertEqual(closure, ["score.py"])


if __name__ == "__main__":
    unittest.main()
