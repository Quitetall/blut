#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Brian Lam
"""Tests for src/exp/blut_score.py, the helper that scores one model with a
suite's score() and the arm's loader (SA-score). No torch: the fake models are
dictionaries.

Run from tools/: python -m unittest -v test_blut_score
"""

import builtins
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
HELPER = os.path.join(HERE, "..", "src", "exp", "blut_score.py")


def write(folder, rel, text):
    path = os.path.join(folder, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(textwrap.dedent(text))
    return path


SCORE_KIND = """
    def score(model, device):
        yield "a", {"kind": model["net"].kind}
"""


def arm_train(kind):
    return f"""
        class Net:
            kind = {kind}

        def load_model(path):
            return {{"net": Net(), "path": path}}

        if __name__ == "__main__":
            raise SystemExit("training must not run while scoring")
    """


class BlutScore(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.suite = os.path.join(self.dir, "suite")
        os.makedirs(os.path.join(self.suite, ".blut"))
        shutil.copy(HELPER, os.path.join(self.suite, ".blut", "blut_score.py"))
        self.model = os.path.join(self.dir, "model")
        os.mkdir(self.model)

    def tearDown(self):
        shutil.rmtree(self.dir)

    def arm(self, name, files):
        folder = os.path.join(self.dir, name)
        os.makedirs(folder, exist_ok=True)
        for rel, text in files.items():
            write(folder, rel, text)
        return folder

    def score(self, code, *extra, loader="train.py:load_model", score="score.py:score",
              pythonpath=(), out_name="items.jsonl"):
        """Run the helper as a scoring node does: from the suite's copy, with
        the suite on PYTHONPATH. Returns (exit code, lines, stderr)."""
        out = os.path.join(self.dir, "out", out_name)
        if os.path.exists(out):
            os.remove(out)
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONPATH": os.pathsep.join([self.suite, *pythonpath]),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        argv = [
            sys.executable, os.path.join(self.suite, ".blut", "blut_score.py"),
            "--score", score, "--suite", self.suite, "--suite-path", ".",
            "--loader", loader, "--code", code, "--code-path", ".",
            "--model", self.model, "--out", out, *extra,
        ]
        done = subprocess.run(argv, cwd=self.suite, env=env, capture_output=True,
                              text=True, timeout=60)
        lines = []
        if os.path.exists(out):
            with open(out, encoding="utf-8") as handle:
                lines = [json.loads(line) for line in handle]
        return done.returncode, lines, done.stderr

    def ok(self, code, *extra, **kw):
        status, lines, err = self.score(code, *extra, **kw)
        self.assertEqual(status, 0, err)
        return lines

    # ── two arms, one suite ──────────────────────────────────────────

    def test_two_arms_with_the_same_file_name_each_get_their_own_class(self):
        write(self.suite, "score.py", """
            def score(model, device):
                yield "a", {"kind": float(model["net"].kind)}
        """)
        # The suite's folder is first on sys.path and holds a train.py of its
        # own: a plain `import train` would find this one for both arms.
        write(self.suite, "train.py", arm_train("0"))
        one = self.arm("arm1", {"train.py": arm_train("1")})
        two = self.arm("arm2", {"train.py": arm_train("2")})
        self.assertEqual(self.ok(one), [{"id": "a", "scores": {"kind": 1.0}}])
        self.assertEqual(self.ok(two), [{"id": "a", "scores": {"kind": 2.0}}])

    def test_the_helper_runs_no_main_block(self):
        write(self.suite, "score.py", """
            def score(model, device):
                yield 7, {"device": 1.0 if device == "cpu" else 0.0}

            if __name__ == "__main__":
                raise SystemExit("the suite's main must not run")
        """)
        arm = self.arm("arm", {"train.py": arm_train("1")})
        self.assertEqual(self.ok(arm), [{"id": "7", "scores": {"device": 1.0}}])

    # ── imports across the boundary ──────────────────────────────────

    def test_an_import_inside_score_that_reaches_the_arm_fails_until_the_suite_holds_it(self):
        write(self.suite, "score.py", """
            def score(model, device):
                import metrics
                yield "a", {"m": metrics.value()}
        """)
        one = self.arm("arm1", {"train.py": arm_train("1"),
                                "metrics.py": "def value():\n    return 1.0\n"})
        two = self.arm("arm2", {"train.py": arm_train("2"),
                                "metrics.py": "def value():\n    return 2.0\n"})
        for arm in (one, two):
            status, lines, err = self.score(arm)
            self.assertEqual(status, 6, err)
            self.assertIn(
                'score.py imports metrics, which is not part of the suite. Add it: '
                '[suite] files = ["metrics.py"]', err)
            self.assertEqual(lines, [])
        # Once the suite holds metrics.py, both arms are scored with it.
        write(self.suite, "metrics.py", "def value():\n    return 0.5\n")
        self.assertEqual(self.ok(one), [{"id": "a", "scores": {"m": 0.5}}])
        self.assertEqual(self.ok(two), [{"id": "a", "scores": {"m": 0.5}}])

    def test_importlib_import_module_is_watched_too(self):
        write(self.suite, "score.py", """
            import importlib

            def score(model, device):
                metrics = importlib.import_module("metrics")
                yield "a", {"m": metrics.value()}
        """)
        arm = self.arm("arm", {"train.py": arm_train("1"),
                               "metrics.py": "def value():\n    return 1.0\n"})
        status, _, err = self.score(arm)
        self.assertEqual(status, 6, err)
        self.assertIn("score.py imports metrics", err)

    def test_a_crossing_that_the_suite_catches_still_fails(self):
        write(self.suite, "score.py", """
            def score(model, device):
                try:
                    import metrics
                except BaseException:
                    metrics = None
                yield "a", {"m": 1.0}
        """)
        arm = self.arm("arm", {"train.py": arm_train("1"),
                               "metrics.py": "def value():\n    return 1.0\n"})
        status, _, err = self.score(arm)
        self.assertEqual(status, 6, err)

    def test_a_live_folder_fails_and_the_arms_own_imports_do_not(self):
        live = os.path.join(self.dir, "live")
        write(live, "livepkg/__init__.py", "VALUE = 3.0\n")
        write(self.suite, "score.py", """
            import livepkg

            def score(model, device):
                yield "a", {"m": livepkg.VALUE}
        """)
        arm = self.arm("arm", {"train.py": arm_train("1")})
        status, lines, err = self.score(arm, pythonpath=[live])
        self.assertEqual(status, 6, err)
        self.assertIn("livepkg", err)
        self.assertIn(os.path.join("live", "livepkg", "__init__.py"), err)
        self.assertIn("a live file nobody hashed", err)
        self.assertEqual(lines, [])
        # An allowed editable package's folder is accepted.
        self.assertEqual(self.ok(arm, "--allow", live, pythonpath=[live]),
                         [{"id": "a", "scores": {"m": 3.0}}])

        # The arm's forward() imports its own module while score() runs.
        write(self.suite, "score.py", """
            def score(model, device):
                yield "a", {"m": model["net"].forward()}
        """)
        arm = self.arm("arm2", {
            "train.py": """
                class Net:
                    def forward(self):
                        import layers
                        return layers.SCALE

                def load_model(path):
                    return {"net": Net()}
            """,
            "layers.py": "SCALE = 4.0\n",
        })
        self.assertEqual(self.ok(arm), [{"id": "a", "scores": {"m": 4.0}}])

    def test_a_file_both_sides_import_must_have_the_same_bytes(self):
        write(self.suite, "score.py", """
            import util

            def score(model, device):
                yield "a", {"m": util.VALUE + model["v"]}
        """)
        write(self.suite, "util.py", "VALUE = 1.0\n")
        train = """
            import util

            def load_model(path):
                return {"v": util.VALUE}
        """
        differs = self.arm("arm1", {"train.py": train, "util.py": "VALUE = 9.0\n"})
        status, lines, err = self.score(differs)
        self.assertEqual(status, 6, err)
        self.assertIn(
            "the suite and the arm both have util.py with different contents; rename one", err)
        self.assertEqual(lines, [])
        same = self.arm("arm2", {"train.py": train, "util.py": "VALUE = 1.0\n"})
        self.assertEqual(self.ok(same), [{"id": "a", "scores": {"m": 2.0}}])

    def test_an_arm_score_py_that_the_arm_never_imports_is_not_compared(self):
        write(self.suite, "score.py", SCORE_KIND.replace("model[\"net\"].kind", "1.0"))
        arm = self.arm("arm", {"train.py": arm_train("1"),
                               "score.py": "def score(model, device):\n    yield 'b', {}\n"})
        self.assertEqual(self.ok(arm), [{"id": "a", "scores": {"kind": 1.0}}])

    # ── failures name the side ───────────────────────────────────────

    def test_a_loader_that_raises_exits_3_and_names_the_arms_file(self):
        write(self.suite, "score.py", SCORE_KIND)
        arm = self.arm("arm", {"train_v2.py": """
            def load_model(path):
                raise RuntimeError("no model.pt in " + path)
        """})
        status, lines, err = self.score(arm, loader="train_v2.py:load_model")
        self.assertEqual(status, 3, err)
        self.assertIn("your load_model() in train_v2.py failed", err)
        self.assertIn('File "train_v2.py", line 3, in load_model', err)
        self.assertIn("RuntimeError: no model.pt in", err)
        self.assertNotIn("blut_score.py", err.replace("blut_score: ", ""))
        self.assertEqual(lines, [])

    def test_a_missing_loader_function_exits_3(self):
        write(self.suite, "score.py", SCORE_KIND)
        arm = self.arm("arm", {"train.py": "X = 1\n"})
        status, _, err = self.score(arm)
        self.assertEqual(status, 3, err)
        self.assertIn("train.py has no function load_model(path)", err)

    def test_a_scorer_that_raises_exits_4_and_names_the_suites_file(self):
        write(self.suite, "score.py", """
            def score(model, device):
                yield "a", {"m": 1.0}
                raise ValueError("bad test file")
        """)
        arm = self.arm("arm", {"train.py": arm_train("1")})
        status, lines, err = self.score(arm)
        self.assertEqual(status, 4, err)
        self.assertIn("score() in score.py failed", err)
        self.assertIn('File "score.py", line 4, in score', err)
        self.assertIn("ValueError: bad test file", err)
        self.assertEqual(lines, [])

    def test_a_suite_that_fails_to_load_exits_4(self):
        write(self.suite, "score.py", "raise ImportError('no numpy')\n")
        arm = self.arm("arm", {"train.py": arm_train("1")})
        status, _, err = self.score(arm)
        self.assertEqual(status, 4, err)
        self.assertIn("score.py failed to load", err)

    def test_a_duplicate_id_and_a_non_numeric_score_exit_5(self):
        arm = self.arm("arm", {"train.py": arm_train("1")})
        write(self.suite, "score.py", """
            def score(model, device):
                yield "a", {"m": 1.0}
                yield "a", {"m": 2.0}
        """)
        status, lines, err = self.score(arm)
        self.assertEqual(status, 5, err)
        self.assertIn("yielded item a twice", err)
        self.assertEqual(lines, [])
        write(self.suite, "score.py", """
            def score(model, device):
                yield "a", {"m": "high"}
        """)
        status, _, err = self.score(arm)
        self.assertEqual(status, 5, err)
        self.assertIn("m = 'high' for item a, which is not a number", err)
        for bad in ('{"m": True}', '{"m": float("inf")}', '{}', '[1.0]'):
            write(self.suite, "score.py", f"""
                def score(model, device):
                    yield "a", {bad}
            """)
            status, _, err = self.score(arm)
            self.assertEqual(status, 5, f"{bad}: {err}")
        write(self.suite, "score.py", """
            def score(model, device):
                return 3
        """)
        status, _, err = self.score(arm)
        self.assertEqual(status, 5, err)
        write(self.suite, "score.py", """
            def score(model, device):
                return iter(())
        """)
        status, _, err = self.score(arm)
        self.assertEqual(status, 5, err)
        self.assertIn("yielded no items", err)

    def test_a_returned_dict_is_one_line_without_an_id(self):
        write(self.suite, "score.py", """
            def score(model, device):
                return {"perplexity": 7.5, "n": 3}
        """)
        arm = self.arm("arm", {"train.py": arm_train("1")})
        self.assertEqual(self.ok(arm), [{"scores": {"n": 3.0, "perplexity": 7.5}}])

    def test_max_items_stops_a_generator_early(self):
        write(self.suite, "score.py", """
            def score(model, device):
                for i in range(1000):
                    if i == 2:
                        raise RuntimeError("went past the limit")
                    yield f"item-{i}", {"m": float(i)}
        """)
        arm = self.arm("arm", {"train.py": arm_train("1")})
        self.assertEqual(
            self.ok(arm, "--max-items", "2"),
            [{"id": "item-0", "scores": {"m": 0.0}}, {"id": "item-1", "scores": {"m": 1.0}}],
        )
        status, _, err = self.score(arm)
        self.assertEqual(status, 4, err)

    def test_args_reach_score_and_nan_is_kept(self):
        write(self.suite, "score.py", """
            def score(model, device, scale=1.0, split="dev"):
                yield split, {"m": scale, "nan": float("nan")}
        """)
        arm = self.arm("arm", {"train.py": arm_train("1")})
        out = os.path.join(self.dir, "out", "items.jsonl")
        status, _, err = self.score(arm, "--args", json.dumps({"scale": 2, "split": "test"}))
        self.assertEqual(status, 0, err)
        with open(out, encoding="utf-8") as handle:
            text = handle.read()
        self.assertEqual(text, '{"id":"test","scores":{"m":2.0,"nan":NaN}}\n')

    def test_a_bad_command_line_exits_2(self):
        write(self.suite, "score.py", SCORE_KIND)
        arm = self.arm("arm", {"train.py": arm_train("1")})
        status, _, err = self.score(arm, loader="train.py")
        self.assertEqual(status, 2, err)
        status, _, err = self.score(arm, "--args", "[1]")
        self.assertEqual(status, 2, err)

    # ── in one process ───────────────────────────────────────────────

    def test_main_puts_the_process_back(self):
        sys.path.insert(0, os.path.dirname(os.path.abspath(HELPER)))
        writes, sys.dont_write_bytecode = sys.dont_write_bytecode, True
        try:
            import blut_score
        finally:
            sys.path.pop(0)
            sys.dont_write_bytecode = writes
        write(self.suite, "score.py", """
            def score(model, device):
                yield "a", {"kind": float(model["net"].kind)}
        """)
        before = (builtins.__import__, importlib.import_module, list(sys.path), os.getcwd())
        results = []
        for kind in ("1", "2"):
            arm = self.arm(f"arm{kind}", {"train.py": arm_train(kind)})
            out = os.path.join(self.dir, f"out{kind}.jsonl")
            code = blut_score.main([
                "--score", "score.py:score", "--suite", self.suite, "--loader",
                "train.py:load_model", "--code", arm, "--model", self.model, "--out", out,
            ])
            self.assertEqual(code, 0)
            with open(out, encoding="utf-8") as handle:
                results.append(json.loads(handle.read()))
        self.assertEqual([r["scores"]["kind"] for r in results], [1.0, 2.0])
        after = (builtins.__import__, importlib.import_module, list(sys.path), os.getcwd())
        self.assertEqual(before, after)
        self.assertFalse([m for m in sys.modules if m.startswith("_blut_")])


if __name__ == "__main__":
    unittest.main()
