#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Brian Lam
"""Tests for src/commands/node/watch_opens.py, the sitecustomize a node's smoke
run gets so the preflight can see which files the program read (SA-node).

Run from tools/: python -m unittest -v test_watch_opens
"""

import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
WATCHER = os.path.join(HERE, "..", "src", "commands", "node", "watch_opens.py")


class WatchOpens(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.watch = os.path.join(self.dir, "watch")
        os.mkdir(self.watch)
        shutil.copy(WATCHER, os.path.join(self.watch, "sitecustomize.py"))
        self.log = os.path.join(self.dir, "opens")

    def tearDown(self):
        shutil.rmtree(self.dir)

    def run_program(self, source, pythonpath=(), watch=True):
        """Run `source` as a node's smoke run does: the watch folder first on
        PYTHONPATH, then `pythonpath`, with BLUT_OPENS set."""
        script = os.path.join(self.dir, "program.py")
        with open(script, "w", encoding="utf-8") as handle:
            handle.write(textwrap.dedent(source))
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "BLUT_OPENS": self.log}
        path = ([self.watch] if watch else []) + list(pythonpath)
        if path:
            env["PYTHONPATH"] = os.pathsep.join(path)
        return subprocess.run(
            [sys.executable, script],
            cwd=self.dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    def opened(self):
        if not os.path.exists(self.log):
            return []
        with open(self.log, "rb") as handle:
            return [p.decode() for p in handle.read().split(b"\0") if p]

    def data(self, name, text="x"):
        path = os.path.join(self.dir, name)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        return path

    def test_a_file_read_in_a_worker_process_is_listed(self):
        read_in_child = self.data("child.txt")
        for method in ("fork", "spawn"):
            with self.subTest(method=method):
                done = self.run_program(
                    f"""
                    import multiprocessing as mp

                    def work(path):
                        with open(path) as handle:
                            return handle.read()

                    if __name__ == "__main__":
                        with mp.get_context({method!r}).Pool(1) as pool:
                            assert pool.apply(work, ({read_in_child!r},)) == "x"
                    """
                )
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertIn(read_in_child, self.opened())

    def test_a_file_opened_and_closed_at_once_is_listed(self):
        brief = self.data("brief.txt")
        done = self.run_program(f"open({brief!r}).close()\n")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn(brief, self.opened())
        self.assertEqual(self.opened().count(brief), 1)

    def test_a_write_is_not_listed(self):
        written = os.path.join(self.dir, "written.txt")
        appended = self.data("appended.txt")
        done = self.run_program(
            f"""
            import os
            with open({written!r}, "w") as handle:
                handle.write("y")
            with open({appended!r}, "a") as handle:
                handle.write("y")
            os.close(os.open({written!r}, os.O_RDWR))
            """
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertNotIn(written, self.opened())
        self.assertNotIn(appended, self.opened())

    def test_the_next_sitecustomize_still_runs(self):
        project = os.path.join(self.dir, "project")
        os.mkdir(project)
        marker = os.path.join(self.dir, "ran")
        with open(os.path.join(project, "sitecustomize.py"), "w", encoding="utf-8") as handle:
            handle.write(f"open({marker!r}, 'w').write('yes')\n")
        brief = self.data("brief.txt")
        done = self.run_program(
            f"""
            import sys
            open({brief!r}).close()
            print(sys.modules["sitecustomize"].__file__)
            """,
            pythonpath=[project],
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue(os.path.exists(marker), "the project's sitecustomize did not run")
        self.assertEqual(
            os.path.realpath(done.stdout.strip()),
            os.path.realpath(os.path.join(project, "sitecustomize.py")),
        )
        self.assertIn(brief, self.opened())

    def test_with_none_stderr_stays_empty(self):
        done = self.run_program(
            """
            import sys
            print(sys.modules["sitecustomize"].__name__)
            """
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stderr, "")
        self.assertEqual(done.stdout.strip(), "sitecustomize")

    def test_without_the_log_variable_nothing_is_written(self):
        script = os.path.join(self.dir, "program.py")
        with open(script, "w", encoding="utf-8") as handle:
            handle.write("open(__file__).close()\n")
        done = subprocess.run(
            [sys.executable, script],
            cwd=self.dir,
            env={"PATH": os.environ.get("PATH", ""), "PYTHONPATH": self.watch},
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stderr, "")
        self.assertFalse(os.path.exists(self.log))


if __name__ == "__main__":
    unittest.main()
