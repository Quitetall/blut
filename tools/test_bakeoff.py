# SPDX-License-Identifier: AGPL-3.0-or-later
"""The H2 bake-off (docs/BAKEOFF.md): verdict.py judges fixtures the right
way and fails closed; the committed criteria, jobs and schedules parse; and
run.sh --dry-run gives both arms the same submissions without touching the
host.

stdlib unittest (CI's release-gates job runs it from tools/).
"""

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from typing import Any

try:
    import tomllib
except ImportError:  # pragma: no cover - Python < 3.11
    tomllib = None

HERE = os.path.dirname(os.path.abspath(__file__))
BAKEOFF = os.path.join(HERE, "..", "scripts", "bakeoff")
FIXTURES = os.path.join(HERE, "fixtures", "bakeoff")
CRITERIA = os.path.join(BAKEOFF, "criteria.toml")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, f"cannot load {path}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


verdict = load_module("verdict", os.path.join(BAKEOFF, "verdict.py"))
bakeoff = load_module("bakeoff", os.path.join(BAKEOFF, "bakeoff.py"))
gen = load_module("gen_fixtures", os.path.join(FIXTURES, "gen_fixtures.py"))


def call(mod, argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = mod.main(argv)
    return code, out.getvalue(), err.getvalue()


def read_tree(root):
    out = {}
    for dirpath, _, files in os.walk(root):
        for name in files:
            path = os.path.join(dirpath, name)
            with open(path, "rb") as f:
                out[os.path.relpath(path, root)] = f.read()
    return out


@unittest.skipIf(tomllib is None, "needs Python 3.11+")
class Verdict(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.runs = os.path.join(self.tmp.name, "runs")
        shutil.copytree(os.path.join(FIXTURES, "runs"), self.runs)

    def judge(self, runs=None, criteria=CRITERIA, extra=()):
        runs = runs or self.runs
        out = os.path.join(self.tmp.name, "verdict.json")
        if os.path.exists(out):
            os.unlink(out)
        argv = ["--criteria", criteria, "--wrappers", f"{runs}/r1-W", f"{runs}/r2-W"]
        argv += ["--blut", f"{runs}/r1-B", f"{runs}/r2-B", "--out", out, *extra]
        code, stdout, stderr = call(verdict, argv)
        v: Any = None  # the verdict's JSON; None when none was written
        if os.path.exists(out):
            with open(out, encoding="utf-8") as f:
                v = json.load(f)
        return code, v, stdout, stderr

    def edit_jobs(self, run, sub, **changes):
        path = os.path.join(self.runs, run, "jobs.jsonl")
        with open(path, encoding="utf-8") as f:
            recs = [json.loads(line) for line in f]
        hit = 0
        for r in recs:
            if r["sub"] == sub:
                r.update(changes)
                hit += 1
        self.assertEqual(hit, 1, f"no {sub} in {run}")
        with open(path, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, sort_keys=True) + "\n")

    def test_committed_fixtures_match_the_generator(self):
        fresh = gen.generate(os.path.join(self.tmp.name, "fresh"))
        self.assertEqual(read_tree(fresh), read_tree(os.path.join(FIXTURES, "runs")))

    def test_clear_win_is_better(self):
        code, v, stdout, _ = self.judge()
        self.assertEqual(code, 0, stdout)
        self.assertEqual(v["overall"], "BETTER")
        self.assertEqual(v["criteria"]["throughput"]["verdict"], "BETTER")
        self.assertEqual(v["criteria"]["responsiveness"]["verdict"], "BETTER")
        self.assertTrue(v["criteria"]["correctness"]["holds"])
        self.assertEqual(v["criteria"]["limits"]["checked"], 11)
        self.assertEqual(len(v["runs"]), 4)
        self.assertRegex(v["criteria_sha256"], r"^[0-9a-f]{64}$")
        self.assertIn("Overall: **BETTER**", stdout)

    def test_correctness_loss_is_worse_even_when_faster(self):
        # b1 passes under the wrappers and fails under blut in one repetition;
        # blut's makespan is still far lower.
        self.edit_jobs("r1-B", "b1", exit=1, tests={"passed": 13, "failed": 1, "ignored": 0})
        code, v, stdout, _ = self.judge()
        self.assertEqual(code, 1, stdout)
        self.assertEqual(v["overall"], "WORSE")
        self.assertEqual(v["criteria"]["correctness"]["verdict"], "WORSE")
        self.assertEqual([loss["sub"] for loss in v["criteria"]["correctness"]["losses"]], ["b1"])
        self.assertEqual(v["criteria"]["throughput"]["verdict"], "BETTER")

    def test_different_test_counts_alone_are_a_loss(self):
        self.edit_jobs("r2-B", "c1", tests={"passed": 229, "failed": 0, "ignored": 4})
        code, v, _, _ = self.judge()
        self.assertEqual(code, 1)
        self.assertEqual(v["overall"], "WORSE")

    def test_flaky_under_wrappers_is_not_better(self):
        self.edit_jobs("r2-W", "d1", exit=1, tests=None)
        code, v, _, _ = self.judge()
        self.assertEqual(code, 1)
        self.assertEqual(v["overall"], "NO DIFFERENCE")
        self.assertEqual([f["sub"] for f in v["criteria"]["correctness"]["flaky"]], ["d1"])

    def test_difference_inside_the_spread_is_no_difference(self):
        runs = gen.generate(os.path.join(self.tmp.name, "spread"), "inside_spread")
        code, v, stdout, _ = self.judge(runs)
        self.assertEqual(code, 1, stdout)
        self.assertEqual(v["overall"], "NO DIFFERENCE")
        row = next(m for m in v["metrics"] if m["id"] == "makespan_s")
        self.assertEqual((row["median_wrappers"], row["median_blut"], row["spread"]), (1650, 1600, 100))
        self.assertEqual(row["verdict"], "NO DIFFERENCE")

    def test_a_superseded_job_that_ran_to_success_is_worse(self):
        self.edit_jobs("r1-B", "a1", exit=0)
        code, v, _, _ = self.judge()
        self.assertEqual(code, 1)
        self.assertEqual(v["criteria"]["supersede"]["verdict"], "WORSE")
        self.assertEqual(v["overall"], "WORSE")

    def test_a_victim_that_ended_before_its_superseding_push_does_not_count(self):
        # The 2026-12-19 ci4 run: a1 ended 116 s before a2 was submitted, so
        # there was nothing to cancel. That is "not exercised", not WORSE.
        for run in ("r1-B", "r2-B"):
            self.edit_jobs(run, "a1", exit=0, start_unix_ms=1800010000000, end_unix_ms=1800010004000)
        _, v, _, _ = self.judge()
        sup = v["criteria"]["supersede"]
        self.assertEqual(sup["verdict"], "NO DIFFERENCE")
        self.assertEqual(sup["ended_before_push"], 2)
        self.assertIn("ended before their superseding push", sup["why"])

    def test_a_victim_live_at_the_push_that_succeeds_is_still_worse(self):
        # Ends 1 s after a2 is submitted: it was live and should have been cancelled.
        self.edit_jobs("r1-B", "a1", exit=0, end_unix_ms=1800010121000)
        code, v, _, _ = self.judge()
        self.assertEqual(v["criteria"]["supersede"]["verdict"], "WORSE")
        self.assertEqual(code, 1)

    def test_a_unit_outside_its_class_slice_is_worse(self):
        self.edit_jobs("r2-B", "c1", limits={"Slice": "app.slice", "MemoryMax": str(12 << 30), "CPUWeight": "20", "IOWeight": "20"})
        code, v, _, _ = self.judge()
        self.assertEqual(code, 1)
        self.assertEqual(v["criteria"]["limits"]["verdict"], "WORSE")
        self.assertIn("Slice 'app.slice'", v["criteria"]["limits"]["problems"][0]["problem"])

    def test_a_unit_without_the_class_memory_cap_is_worse(self):
        self.edit_jobs("r1-B", "b1", limits={"Slice": "ci.slice", "MemoryMax": "infinity", "CPUWeight": "20", "IOWeight": "20"})
        code, v, _, _ = self.judge()
        self.assertEqual(code, 1)
        self.assertEqual(v["criteria"]["limits"]["verdict"], "WORSE")

    def test_a_job_without_a_recorded_unit_is_worse(self):
        self.edit_jobs("r1-B", "d1", unit=None, limits=None)
        code, v, _, _ = self.judge()
        self.assertEqual(code, 1)
        self.assertEqual(v["criteria"]["limits"]["verdict"], "WORSE")

    def test_the_planted_hog_must_die(self):
        self.edit_jobs("r1-B", "h1", exit=0)
        code, v, _, _ = self.judge()
        self.assertEqual(code, 1)
        self.assertEqual(v["criteria"]["limits"]["verdict"], "WORSE")

    def test_an_oom_kill_outside_the_jobs_is_worse(self):
        path = os.path.join(self.runs, "r2-B", "metrics.json")
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
        m["oom_kill_delta"] = 2  # the hog's one, and one more elsewhere
        with open(path, "w", encoding="utf-8") as f:
            json.dump(m, f)
        code, v, _, _ = self.judge()
        self.assertEqual(code, 1)
        self.assertEqual(v["criteria"]["resource_safety"]["verdict"], "WORSE")

    def edit_metrics(self, run, **changes):
        path = os.path.join(self.runs, run, "metrics.json")
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
        for k, val in changes.items():
            if val is None:
                m.pop(k, None)
            else:
                m[k] = val
        with open(path, "w", encoding="utf-8") as f:
            json.dump(m, f)

    def test_every_process_of_the_planted_unit_is_the_plants_own(self):
        # OOMPolicy=kill: one OOM in the hog's unit kills its five processes,
        # and /proc/vmstat counts each. The kernel counted all five in the
        # hog's unit (oom_kill_planted), so none is outside the jobs.
        for run in ("r1-B", "r2-B"):
            self.edit_metrics(run, oom_kill_delta=5, oom_kill_planted=5)
        code, v, _, _ = self.judge()
        row = next(m for m in v["metrics"] if m["id"] == "oom_outside_jobs")
        self.assertEqual(row["blut"], [0, 0], row)
        self.assertNotEqual(row["verdict"], "WORSE", row)

    def test_a_kill_beside_the_planted_unit_still_counts(self):
        self.edit_metrics("r2-B", oom_kill_delta=6, oom_kill_planted=5)
        code, v, _, _ = self.judge()
        self.assertEqual(code, 1)
        row = next(m for m in v["metrics"] if m["id"] == "oom_outside_jobs")
        self.assertEqual(sorted(row["blut"]), [0, 1], row)
        self.assertEqual(v["criteria"]["resource_safety"]["verdict"], "WORSE")

    def test_metrics_without_the_planted_kill_count_exit_2(self):
        # A metrics.json from before the attribution cannot say whose the
        # kills were: fail closed rather than guess.
        self.edit_metrics("r1-B", oom_kill_planted=None)
        code, v, _, stderr = self.judge()
        self.assertEqual(code, 2, stderr)
        self.assertIn("oom_kill_planted", stderr)

    def test_missing_inputs_exit_2(self):
        for name in ("summary.json", "jobs.jsonl", "metrics.json", "broker.toml"):
            with self.subTest(name=name):
                runs = os.path.join(self.tmp.name, f"miss-{name}")
                shutil.copytree(self.runs, runs)
                os.unlink(os.path.join(runs, "r2-B", name))
                code, v, _, stderr = self.judge(runs)
                self.assertEqual(code, 2, stderr)
                self.assertIsNone(v)
                self.assertIn(name, stderr)

    def test_truncated_inputs_exit_2(self):
        for name in ("summary.json", "jobs.jsonl", "metrics.json"):
            with self.subTest(name=name):
                runs = os.path.join(self.tmp.name, f"trunc-{name}")
                shutil.copytree(self.runs, runs)
                path = os.path.join(runs, "r1-W", name)
                with open(path, "rb") as f:
                    data = f.read()
                with open(path, "wb") as f:
                    f.write(data[: len(data) // 2])
                code, _, _, stderr = self.judge(runs)
                self.assertEqual(code, 2, stderr)

    def test_an_unfinished_job_exits_2(self):
        self.edit_jobs("r1-B", "d1", timed_out=True)
        code, _, _, stderr = self.judge()
        self.assertEqual(code, 2)
        self.assertIn("incomplete", stderr)

    def test_too_few_repetitions_exit_2(self):
        argv = ["--criteria", CRITERIA, "--wrappers", f"{self.runs}/r1-W", "--blut", f"{self.runs}/r1-B"]
        code, _, stderr = call(verdict, argv)
        self.assertEqual(code, 2)
        self.assertIn("repetition", stderr)

    def test_runs_of_different_schedules_exit_2(self):
        path = os.path.join(self.runs, "r2-B", "summary.json")
        with open(path, encoding="utf-8") as f:
            s = json.load(f)
        s["run"]["bakeoff"]["schedule_sha256"] = "c" * 64
        with open(path, "w", encoding="utf-8") as f:
            json.dump(s, f)
        code, _, _, stderr = self.judge()
        self.assertEqual(code, 2)
        self.assertIn("different schedule", stderr)

    def test_a_smoke_run_is_never_a_verdict(self):
        path = os.path.join(self.runs, "r1-B", "summary.json")
        with open(path, encoding="utf-8") as f:
            s = json.load(f)
        s["run"]["bakeoff"]["smoke"] = True
        with open(path, "w", encoding="utf-8") as f:
            json.dump(s, f)
        code, _, _, stderr = self.judge()
        self.assertEqual(code, 2)
        self.assertIn("SMOKE", stderr)
        code, v, _, _ = self.judge(extra=("--smoke",))
        self.assertEqual(code, 0)
        self.assertTrue(v["overall"].startswith("SMOKE"))

    def test_a_not_quiet_run_exits_2(self):
        path = os.path.join(self.runs, "r1-W", "summary.json")
        with open(path, encoding="utf-8") as f:
            s = json.load(f)
        s["exit_code"] = 3
        with open(path, "w", encoding="utf-8") as f:
            json.dump(s, f)
        code, _, _, stderr = self.judge()
        self.assertEqual(code, 2)
        self.assertIn("not quiet", stderr)

    def test_a_run_given_as_the_wrong_arm_exits_2(self):
        argv = ["--criteria", CRITERIA, "--wrappers", f"{self.runs}/r1-B", f"{self.runs}/r2-W"]
        argv += ["--blut", f"{self.runs}/r1-W", f"{self.runs}/r2-B"]
        self.assertEqual(call(verdict, argv)[0], 2)


@unittest.skipIf(tomllib is None, "needs Python 3.11+")
class Criteria(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        with open(CRITERIA, encoding="utf-8") as f:
            self.text = f.read()

    def refused(self, text, needle):
        path = os.path.join(self.tmp.name, "criteria.toml")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        with self.assertRaises(verdict.InputError) as cm:
            verdict.load_criteria(path)
        self.assertIn(needle, str(cm.exception))
        argv = ["--criteria", path, "--wrappers", "x", "--blut", "y"]
        self.assertEqual(call(verdict, argv)[0], 2)

    def test_the_committed_criteria_parse(self):
        crit = verdict.load_criteria(CRITERIA)
        self.assertEqual(crit["min_reps"], 2)
        self.assertEqual(crit["strict_win"], ["throughput", "responsiveness"])
        self.assertEqual({m["criterion"] for m in crit["metric"]}, set(verdict.METRIC_CRITERIA))

    def test_an_unknown_top_level_key_is_refused(self):
        self.refused(self.text.replace("min_reps = 2\n", "min_reps = 2\nbonus_points = 3\n"), "bonus_points")

    def test_an_unknown_section_key_is_refused(self):
        self.refused(self.text.replace("[supersede]\n", "[supersede]\nlenient = true\n"), "lenient")

    def test_an_unknown_metric_key_is_refused(self):
        self.refused(self.text.replace('id = "makespan_s"\n', 'id = "makespan_s"\nweight = 2\n'), "weight")

    def test_an_unknown_derived_metric_is_refused(self):
        self.refused(self.text.replace('id = "makespan_s"', 'id = "vibes_s"'), "vibes_s")

    def test_another_schema_is_refused(self):
        self.refused(self.text.replace("blut.bakeoff-criteria/v1", "blut.bakeoff-criteria/v0"), "schema")


@unittest.skipIf(tomllib is None, "needs Python 3.11+")
class JobsAndSchedules(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.jobs = bakeoff.load_jobs(os.path.join(BAKEOFF, "jobs.toml"))

    def write(self, name, text):
        path = os.path.join(self.tmp.name, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def test_the_committed_schedules_parse(self):
        names = sorted(n for n in os.listdir(BAKEOFF) if re.fullmatch(r"schedule-.+\.toml", n))
        self.assertEqual(
            names,
            [
                "schedule-away-smoke.toml",
                "schedule-away.toml",
                "schedule-ci4.toml",
                "schedule-ci4s.toml",
                "schedule-cluster-smoke.toml",
                "schedule-cluster.toml",
                "schedule-present-smoke.toml",
                "schedule-present.toml",
                "schedule-smoke.toml",
                "schedule-trace13.toml",
            ],
        )
        for name in names:
            sched = bakeoff.load_schedule(os.path.join(BAKEOFF, name), self.jobs["jobs"])
            self.assertIn(sched["kind"], ("jobs", "trace"))

    def test_ci4_supersedes_its_first_push(self):
        sched = bakeoff.load_schedule(os.path.join(BAKEOFF, "schedule-ci4.toml"), self.jobs["jobs"])
        victims = {s["id"]: s["victim_of"] for s in sched["submits"] if s["victim_of"]}
        self.assertEqual(victims, {"a1": "a2"})
        projects = {self.jobs["jobs"][s["job"]]["project"] for s in sched["submits"] if s["at"] <= 120}
        self.assertGreaterEqual(len(projects), 3)

    def test_ci4s_supersedes_while_the_first_push_is_live(self):
        sched = bakeoff.load_schedule(os.path.join(BAKEOFF, "schedule-ci4s.toml"), self.jobs["jobs"])
        subs = {s["id"]: s for s in sched["submits"]}
        self.assertEqual({k: s["victim_of"] for k, s in subs.items() if s["victim_of"]}, {"a1": "a2"})
        self.assertLessEqual(subs["a2"]["at"] - subs["a1"]["at"], 2)

    def test_every_commit_is_pinned(self):
        for job in self.jobs["jobs"].values():
            if job["source"]:
                self.assertRegex(job["commit"], r"^[0-9a-f]{40}$")

    def test_an_unknown_job_key_is_refused(self):
        path = self.write(
            "jobs.toml",
            'schema = "blut.bakeoff-jobs/v1"\nwork_root = "/w"\n[job.x]\nproject = "p"\nrun = ["true"]\nretries = 3\n',
        )
        with self.assertRaises(bakeoff.BakeoffError) as cm:
            bakeoff.load_jobs(path)
        self.assertIn("retries", str(cm.exception))

    def test_an_unknown_schedule_key_is_refused(self):
        path = self.write(
            "s.toml",
            'schema = "blut.bakeoff-schedule/v1"\nname = "x"\nkind = "jobs"\n'
            '[[submit]]\nid = "s1"\njob = "smoke-fmt"\npriority = 5\n',
        )
        with self.assertRaises(bakeoff.BakeoffError) as cm:
            bakeoff.load_schedule(path, self.jobs["jobs"])
        self.assertIn("priority", str(cm.exception))

    def test_a_batch_job_is_never_superseded(self):
        path = self.write(
            "s.toml",
            'schema = "blut.bakeoff-schedule/v1"\nname = "x"\nkind = "jobs"\n'
            '[[submit]]\nid = "s1"\njob = "mem-hog"\nref = "refs/heads/x"\ngeneration = 1\n',
        )
        with self.assertRaises(bakeoff.BakeoffError):
            bakeoff.load_schedule(path, self.jobs["jobs"])

    def test_test_counts(self):
        text = (
            "test result: ok. 12 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.1s\n"
            "test result: FAILED. 3 passed; 2 failed; 0 ignored; 0 measured\n"
            "     Summary [  10.0s] 40 tests run: 39 passed, 1 failed, 2 skipped\n"
            "==== 5 passed, 1 skipped in 0.42s ====\n"
        )
        self.assertEqual(bakeoff.test_counts(text), {"passed": 59, "failed": 3, "ignored": 4})
        self.assertIsNone(bakeoff.test_counts("gate: ok\n"))

    def test_read_stamp(self):
        path = self.write(
            "a.stamp",
            "1800000000123\ncgroup=/user.slice/user@1000.service/ci.slice/blut-x.service\nunit=blut-x.service\n"
            "Slice=ci.slice\nMemoryMax=12884901888\nCPUWeight=20\nIOWeight=20\n",
        )
        st = bakeoff.read_stamp(path)
        self.assertEqual(st["start_unix_ms"], 1800000000123)
        self.assertEqual(st["unit"], "blut-x.service")
        self.assertEqual(st["limits"]["MemoryMax"], "12884901888")
        self.assertIsNone(bakeoff.read_stamp(path + ".missing")["start_unix_ms"])


class Stamp(unittest.TestCase):
    """stamp.sh's start is the wall clock in ms, whatever `date` prints."""

    def test_the_start_is_the_wall_clock_without_date(self):
        # uutils date (Ubuntu 26.04) prints %3N without its leading zeros, so
        # x.024 s read as x.240 and a job "started" after it ended. A `date`
        # that lies proves stamp.sh no longer asks it.
        with tempfile.TemporaryDirectory() as tmp:
            bindir = os.path.join(tmp, "bin")
            os.makedirs(bindir)
            for name, text in {"date": "#!/bin/sh\necho 1\n", "systemctl": "#!/bin/sh\n"}.items():
                path = os.path.join(bindir, name)
                with open(path, "w", encoding="utf-8") as f:
                    f.write(text)
                os.chmod(path, 0o755)
            env = dict(os.environ, PATH=f"{bindir}:{os.environ.get('PATH', '/usr/bin:/bin')}")
            stamp = os.path.join(tmp, "s.stamp")
            for _ in range(20):
                before = int(time.time() * 1000)
                subprocess.run(
                    [os.path.join(BAKEOFF, "stamp.sh"), stamp, "--", "true"],
                    env=env, timeout=30, check=True,
                )
                after = int(time.time() * 1000)
                start = bakeoff.read_stamp(stamp)["start_unix_ms"]
                self.assertTrue(before <= start <= after, (before, start, after))


@unittest.skipIf(tomllib is None, "needs Python 3.11+")
class Replay(unittest.TestCase):
    """bakeoff.py replay through a stub wrapper: records, stamps and test counts."""

    def test_arm_w_replay_writes_job_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            bindir = os.path.join(tmp, "bin")
            os.makedirs(bindir)
            stubs = {
                # The installed wrapper's place: run the command as given.
                "heavy": '#!/bin/sh\nexec "$@"\n',
                # stamp.sh reads the unit's limits; nothing reaches the user manager.
                "systemctl": '#!/bin/sh\nprintf "Slice=ci.slice\\nMemoryMax=infinity\\nCPUWeight=20\\n"\n',
            }
            for name, text in stubs.items():
                path = os.path.join(bindir, name)
                with open(path, "w", encoding="utf-8") as f:
                    f.write(text)
                os.chmod(path, 0o755)
            jobs = os.path.join(tmp, "jobs.toml")
            with open(jobs, "w", encoding="utf-8") as f:
                f.write(
                    'schema = "blut.bakeoff-jobs/v1"\n'
                    f'work_root = "{tmp}/clones"\n'
                    '[job.ok]\nproject = "p1"\nrun = ["sh", "-c", '
                    '"echo \'test result: ok. 3 passed; 0 failed; 1 ignored; 0 measured\'"]\n'
                    '[job.bad]\nproject = "p2"\nrun = ["sh", "-c", "exit 4"]\n'
                )
            sched = os.path.join(tmp, "s.toml")
            with open(sched, "w", encoding="utf-8") as f:
                f.write(
                    'schema = "blut.bakeoff-schedule/v1"\nname = "t"\nkind = "jobs"\nwindow = "60s"\n'
                    '[[submit]]\nid = "s1"\njob = "ok"\n[[submit]]\nid = "s2"\nat = 0.5\njob = "bad"\n'
                )
            run_dir = os.path.join(tmp, "run")
            env = dict(os.environ, PATH=f"{bindir}:{os.environ.get('PATH', '/usr/bin:/bin')}")
            r = subprocess.run(
                [sys.executable, os.path.join(BAKEOFF, "bakeoff.py"), "replay", "--jobs", jobs, "--schedule", sched,
                 "--arm", "W", "--run-dir", run_dir, "--wrappers-dir", bindir],
                capture_output=True, text=True, timeout=120, env=env, check=False,
            )
            self.assertEqual(r.returncode, 1, r.stderr)  # s2 exits 4
            with open(os.path.join(run_dir, "jobs.jsonl"), encoding="utf-8") as f:
                recs = {rec["sub"]: rec for rec in map(json.loads, f)}
            self.assertEqual(sorted(recs), ["s1", "s2"])
            ok, bad = recs["s1"], recs["s2"]
            self.assertEqual((ok["exit"], bad["exit"]), (0, 4))
            self.assertEqual(ok["tests"], {"passed": 3, "failed": 0, "ignored": 1})
            self.assertIsNone(bad["tests"])
            self.assertLessEqual(ok["submit_unix_ms"], ok["start_unix_ms"])
            self.assertLessEqual(ok["start_unix_ms"], ok["end_unix_ms"])
            self.assertEqual(ok["kind"], "jobs")
            if ok["unit"]:
                self.assertEqual(ok["limits"]["Slice"], "ci.slice")
            self.assertIsNotNone(ok["driver_cpu_s"])


@unittest.skipIf(tomllib is None, "needs Python 3.11+")
class DryRun(unittest.TestCase):
    """run.sh --dry-run prints both arms' commands and runs nothing."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        # A shim for every host program run.sh could start: each logs and exits 97.
        self.log = os.path.join(self.tmp.name, "calls.log")
        self.shim = os.path.join(self.tmp.name, "shim")
        with open(self.shim, "w", encoding="utf-8") as f:
            f.write(f'#!/bin/sh\necho "$0 $*" >> {self.log}\nexit 97\n')
        os.chmod(self.shim, 0o755)

    def dry_run(self, schedule):
        env = dict(os.environ)
        env.update(
            BLUT_BAKEOFF_SYSTEMD_RUN=self.shim,
            BLUT_BAKEOFF_SYSTEMCTL=self.shim,
            BLUT_BAKEOFF_PYTHON=sys.executable,
            TMPDIR=self.tmp.name,
        )
        r = subprocess.run(
            ["bash", os.path.join(BAKEOFF, "run.sh"), "--schedule", os.path.join(BAKEOFF, schedule), "--dry-run", "--id", "t1"],
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
            check=False,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse(os.path.exists(self.log), "a dry run started a host program")
        self.assertFalse(os.path.exists("/tmp/blut-bakeoff-t1"), "a dry run made its work directory")
        arms, cur = {}, None
        for line in r.stdout.splitlines():
            m = re.match(r"## arm ([WB])$", line)
            if m:
                cur = arms.setdefault(m.group(1), [])
                continue
            if cur is not None and line.startswith("+"):
                cur.append(line)
        return r.stdout, arms

    def test_ci4_both_arms_submit_the_same_jobs(self):
        stdout, arms = self.dry_run("schedule-ci4.toml")
        self.assertEqual(set(arms), {"W", "B"})
        self.assertEqual(len(arms["W"]), 6)
        self.assertEqual(arms["W"], arms["B"])  # "+<at>s <id> <job>@<commit> [class; tag]"
        self.assertIn("repetition 2: arms B W", stdout)
        w = re.search(r"## arm W\n(.*?)## arm B", stdout, re.S).group(1)
        b = stdout.split("## arm B", 1)[1]
        self.assertIn("/.local/bin/heavy", w)
        self.assertNotIn("BLUT_BROKER_CONFIG", w)
        self.assertIn("rN-B/state/bin/heavy", b)
        self.assertIn("BLUT_BROKER_CONFIG=/tmp/blut-bakeoff-t1/rN-B/state/broker.toml", b)
        self.assertIn("BAKEOFF_SUPERSEDE_KEY=blut/blut-fast", b)
        self.assertIn("HEAVY_CLASS=batch", b)
        # Every command goes through stamp.sh, then timeout, then the job.
        self.assertEqual(stdout.count("stamp.sh"), 12)

    def test_trace13_both_arms_launch_the_same_jobs(self):
        _, arms = self.dry_run("schedule-trace13.toml")

        def jobs(lines):
            return [re.match(r"(\+\S+ \S+ \[\w+\])", line).group(1) for line in lines]

        self.assertEqual(len(arms["W"]), 14)
        self.assertEqual(jobs(arms["W"]), jobs(arms["B"]))
        # Arm B's blut run holds the slots arm W's wrappers take for each job.
        launched = {}
        for line in arms["B"]:
            m = re.match(r"\+\S+ (\S+) \[(\w+)\]: .*? run --class (\w+) .*?jobs/blut-resp-\1\.toml$", line)
            self.assertIsNotNone(m, line)
            self.assertEqual(m.group(2), m.group(3), line)
            launched[m.group(1)] = re.findall(r" --pool (\S+)", line)
        self.assertEqual(launched, WrapperPools.trace13_pools())
        self.assertFalse(any("--pool" in line for line in arms["W"]), arms["W"])

    def test_without_yes_or_a_quiet_host_nothing_starts(self):
        env = dict(os.environ, BLUT_BAKEOFF_SYSTEMD_RUN=self.shim, BLUT_BAKEOFF_SYSTEMCTL=self.shim, TMPDIR=self.tmp.name)
        r = subprocess.run(
            ["bash", os.path.join(BAKEOFF, "run.sh"), "--schedule", os.path.join(BAKEOFF, "schedule-smoke.toml"),
             "--out", os.path.join(self.tmp.name, "out"), "--blut", "/bin/true", "--smoke", "--id", "t2"],
            capture_output=True, text=True, timeout=120, env=env, check=False,
        )
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("--yes", r.stderr)
        self.assertFalse(os.path.exists(self.log), "run.sh started a host program without --yes")
        self.assertFalse(os.path.exists("/tmp/blut-bakeoff-t2"))


@unittest.skipIf(tomllib is None, "needs Python 3.11+")
class WrapperPools(unittest.TestCase):
    """Arm B holds the slots arm W's wrappers hold: the candidate broker.toml
    defines the heavy-* pools with the installed wrappers' slot counts, the S5
    shim takes them, and a trace job's `blut run` names the same pools and class
    the shim would give it. The shim runs for real here, with a recording
    `blut` that runs nothing."""

    CANDIDATE = os.path.join(BAKEOFF, "broker.candidate.toml")
    TRACE13 = os.path.join(HERE, "..", "scripts", "responsiveness", "trace-ci13.jsonl")
    # The installed wrappers' slots (~/.local/bin/heavy, 2026-12-24): 4tb 2 per
    # default caller and 4 with HEAVY_SLOTS=4 (HPR); wd 4 (8 until 2026-12-21);
    # oneoff 2.
    INSTALLED = {"heavy-4tb": 4, "heavy-4tb-default": 2, "heavy-wd": 4, "heavy-oneoff": 2}
    # What contrib/wrappers/heavy takes per wrapper with HEAVY_SLOTS unset.
    SHIM = {
        "heavy": ["heavy-4tb", "heavy-4tb-default"],
        "heavy:4tb": ["heavy-4tb", "heavy-4tb-default"],
        "heavy:wd": ["heavy-wd"],
        "oneoff": ["heavy-oneoff"],
        "priority-build": ["heavy-wd"],
    }

    @classmethod
    def trace13(cls):
        with open(cls.TRACE13, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    @classmethod
    def trace13_pools(cls):
        """job -> the pools arm B's blut run must take one slot of, per node."""
        return {j["job"]: cls.SHIM[j.get("wrapper", "heavy")] for j in cls.trace13()}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.load = load_module("load", bakeoff.LOAD_PY)
        self.jobs = bakeoff.load_jobs(os.path.join(BAKEOFF, "jobs.toml"))

    def arm_b(self):
        """A run's arm-B paths, its bin/ (install_bin: the S5 shims and the
        run's blut wrapper) over a recording blut that runs nothing."""
        root = tempfile.mkdtemp(dir=self.tmp.name)
        paths = bakeoff.run_paths(os.path.join(root, "state"), root, "~/.local/bin")
        paths.update(path="/usr/bin:/bin", work_root=root, log=os.path.join(root, "blut.argv"))
        fake = os.path.join(root, "real-blut")
        with open(fake, "w", encoding="utf-8") as f:
            f.write(f'#!/bin/sh\nfor a in "$@"; do printf "%s\\n" "$a"; done > "{paths["log"]}"\n')
        os.chmod(fake, 0o755)
        bakeoff.install_bin(paths, fake)
        return paths

    def chain(self, prog, env, paths=None, want_blut=True):
        """Run arm B's `prog` on `true`; the argv blut got, or None when the
        shim took its flock body instead (which runs `true`, nothing else)."""
        paths = paths or self.arm_b()
        root = os.path.dirname(paths["state"])
        home, run = os.path.join(root, "home"), os.path.join(root, "run")
        os.makedirs(home, exist_ok=True)
        os.makedirs(run, exist_ok=True)
        # A clean environment: no HEAVY_* of the caller's, no host helper under
        # $HOME (priority-build's build-cap and wmd-build-dir), no systemd bus.
        full = {"PATH": f"{paths['bindir']}:{paths['path']}", "HOME": home, "XDG_RUNTIME_DIR": run, "LANG": "C"}
        full.update(env)
        self.assertTrue(full["PATH"].startswith(paths["bindir"] + ":"), full["PATH"])
        r = subprocess.run([os.path.join(paths["bindir"], prog), "true"], cwd=root, env=full,
                           capture_output=True, text=True, timeout=60, check=False)
        self.assertEqual(r.returncode, 0, r.stderr)
        if not want_blut:
            return None if not os.path.exists(paths["log"]) else "blut was called"
        self.assertTrue(os.path.exists(paths["log"]), f"{prog} never called blut (the flock body ran): {r.stderr}")
        with open(paths["log"], encoding="utf-8") as f:
            argv = f.read().splitlines()
        self.assertEqual(argv[-2:], ["--", "true"])
        return argv

    @staticmethod
    def flag(argv, name):
        return argv[argv.index(name) + 1]

    def test_the_candidate_defines_the_pools_with_the_installed_slot_counts(self):
        with open(self.CANDIDATE, "rb") as f:
            pools = tomllib.load(f)["pools"]
        self.assertEqual({k: v["slots"] for k, v in pools.items() if k.startswith("heavy-")}, self.INSTALLED)
        # The ledger pools count the installed wrappers' own flock files.
        for name, prefix in (("heavy-4tb", "4tb-slot"), ("heavy-wd", "wd-slot"), ("heavy-oneoff", "oneoff-slot")):
            self.assertEqual(pools[name]["legacy_prefix"], prefix)
            self.assertEqual(pools[name]["legacy_flock_dir"], "${XDG_RUNTIME_DIR:-/tmp}/heavy")
        self.assertEqual(set(self.load.WRAPPER_POOLS), set(bakeoff.WRAPPERS))
        self.assertLessEqual({p for ps in self.load.WRAPPER_POOLS.values() for p in ps}, set(pools))

    def test_load_py_names_the_pools_and_class_the_shim_takes(self):
        for wrapper, (wrap_env, prog) in bakeoff.WRAPPERS.items():
            for cls in ("ci", "batch"):
                with self.subTest(wrapper=wrapper, cls=cls):
                    argv = self.chain(prog, {"BLUT_BROKER_CONFIG": self.CANDIDATE, "HEAVY_CLASS": cls, **wrap_env})
                    self.assertEqual(argv[0], "run")
                    self.assertEqual(self.flag(argv, "--class"), cls)
                    needs = self.flag(argv, "--needs").split(",")
                    self.assertEqual(needs, [f"pool={p}:1" for p in self.load.WRAPPER_POOLS[wrapper]])
                    self.assertEqual(list(self.load.WRAPPER_POOLS[wrapper]), self.SHIM[wrapper])

    def test_without_the_pools_the_shim_takes_no_blut_slot(self):
        # The shim's own fallback, which check_pools keeps a trace replay from
        # reaching silently: no heavy-* pool, no blut lease.
        broker = os.path.join(self.tmp.name, "broker.toml")
        with open(broker, "w", encoding="utf-8") as f:
            f.write("[queue.slices]\nci = \"ci.slice\"\n")
        self.assertIsNone(self.chain("oneoff", {"BLUT_BROKER_CONFIG": broker, "HEAVY_CLASS": "ci"}, want_blut=False))

    def emit(self, arm, schedule):
        sched = bakeoff.load_schedule(os.path.join(BAKEOFF, schedule), self.jobs["jobs"])
        paths = bakeoff.run_paths(os.path.join(self.tmp.name, "state"), self.tmp.name, "~/.local/bin")
        out = os.path.join(self.tmp.name, f"load-{arm}-{schedule}")
        argv = bakeoff.trace_emit_argv(arm, sched, paths, out, os.path.join(self.tmp.name, "scratch"))
        code, _, err = call(self.load, argv[1:])
        self.assertEqual(code, 0, err)
        with open(os.path.join(out, "launch.jsonl"), encoding="utf-8") as f:
            return argv, out, {rec["job"]: rec for rec in map(json.loads, f)}

    def test_trace13_arm_b_submits_what_the_shim_would(self):
        emit, out, launch = self.emit("B", "schedule-trace13.toml")
        self.assertIn("--wrapper-pools", emit)
        trace = {j["job"]: j for j in self.trace13()}
        self.assertEqual(set(launch), set(trace))
        shim, taken = {}, {}
        for job, rec in sorted(launch.items()):
            wrapper, cls = trace[job].get("wrapper", "heavy"), trace[job]["class"]
            with self.subTest(job=job, wrapper=wrapper):
                argv = rec["argv"]
                self.assertEqual(argv[1], "run")
                taken[job] = [argv[i + 1] for i, a in enumerate(argv[:-1]) if a == "--pool"]
                key = (wrapper, cls)
                if key not in shim:
                    wrap_env, prog = bakeoff.WRAPPERS[wrapper]
                    shim[key] = self.chain(prog, {"BLUT_BROKER_CONFIG": self.CANDIDATE, "HEAVY_CLASS": cls, **wrap_env})
                # The class and the pools (one slot of each) are the shim's.
                self.assertEqual(self.flag(argv, "--class"), self.flag(shim[key], "--class"))
                self.assertEqual([f"pool={p}:1" for p in taken[job]], self.flag(shim[key], "--needs").split(","))
                # Every node declares needs, so `--pool` gives every node the slots.
                with open(os.path.join(out, rec["file"]), "rb") as f:
                    nodes = tomllib.load(f)["node"]
                self.assertTrue(nodes and all(n.get("needs") for n in nodes), nodes)
        self.assertEqual(taken, self.trace13_pools())
        # p01-p03 (priority-build) and p10-p13 (heavy:wd) share wd's 4 slots,
        # p04-p09 (oneoff) oneoff's 2, and the trial (heavy) 4tb's 2 default slots.
        self.assertEqual(sorted(j for j, p in taken.items() if p == ["heavy-wd"]),
                         ["p01", "p02", "p03", "p10", "p11", "p12", "p13"])
        self.assertEqual(sorted(j for j, p in taken.items() if p == ["heavy-oneoff"]),
                         ["p04", "p05", "p06", "p07", "p08", "p09"])
        self.assertEqual(taken["trial"], ["heavy-4tb", "heavy-4tb-default"])
        bakeoff.check_pools(out, self.CANDIDATE)

    def test_only_arm_b_against_arm_w_takes_the_pools(self):
        argv, _, launch = self.emit("W", "schedule-trace13.toml")
        self.assertNotIn("--wrapper-pools", argv)
        self.assertFalse(any("--pool" in r["argv"] for r in launch.values()))
        for schedule in ("schedule-present.toml", "schedule-away.toml", "schedule-cluster.toml"):
            for arm in bakeoff.load_schedule(os.path.join(BAKEOFF, schedule), self.jobs["jobs"])["arms"]:
                with self.subTest(schedule=schedule, arm=arm):
                    sched = bakeoff.load_schedule(os.path.join(BAKEOFF, schedule), self.jobs["jobs"])
                    paths = bakeoff.run_paths(os.path.join(self.tmp.name, "state"), self.tmp.name, "~/.local/bin")
                    self.assertNotIn("--wrapper-pools", bakeoff.trace_emit_argv(arm, sched, paths, "o", "s"))
        code, _, err = call(self.load, ["emit", "--trace", self.TRACE13, "--arm", "wrappers", "--wrapper-pools",
                                        "--out", os.path.join(self.tmp.name, "x"), "--scratch", os.path.join(self.tmp.name, "s")])
        self.assertEqual(code, 2)
        self.assertIn("--wrapper-pools is the blut arm's", err)

    def test_a_replay_refuses_a_broker_without_the_pools(self):
        _, out, _ = self.emit("B", "schedule-trace13.toml")
        broker = os.path.join(self.tmp.name, "broker.toml")
        with open(self.CANDIDATE, encoding="utf-8") as f:
            text = f.read()
        with open(broker, "w", encoding="utf-8") as f:
            f.write(text.replace("[pools.heavy-oneoff]", "[pools.something-else]"))
        with self.assertRaisesRegex(bakeoff.BakeoffError, "defines no pool heavy-oneoff"):
            bakeoff.check_pools(out, broker)

    def test_ci4_arm_b_takes_the_pools_through_the_shim(self):
        # ci4 and ci4s are jobs schedules: arm B calls the S5 shim itself, which
        # takes the pools; the run's blut wrapper appends needs_extra.
        expect = {
            "a1": ("ci", "pool=heavy-4tb:1,pool=heavy-4tb-default:1"),
            "b1": ("ci", "pool=heavy-4tb:1,pool=heavy-4tb-default:1"),
            "c1": ("ci", "pool=heavy-4tb:1,pool=heavy-4tb-default:1"),
            "h1": ("batch", "pool=heavy-wd:1,ram=1G"),
            "d1": ("ci", "pool=heavy-4tb:1"),  # hpr-lint: HEAVY_SLOTS=4
            "a2": ("ci", "pool=heavy-4tb:1,pool=heavy-4tb-default:1"),
        }
        for schedule in ("schedule-ci4.toml", "schedule-ci4s.toml"):
            sched = bakeoff.load_schedule(os.path.join(BAKEOFF, schedule), self.jobs["jobs"])
            self.assertEqual(sorted(s["id"] for s in sched["submits"]), sorted(expect))
            for sub in sched["submits"]:
                with self.subTest(schedule=schedule, sub=sub["id"]):
                    job = self.jobs["jobs"][sub["job"]]
                    paths = self.arm_b()
                    _cwd, env, argv = bakeoff.command("B", sub, job, paths)
                    # The job's own command is replaced by `true` (chain): only
                    # the wrapper and its environment decide the class and needs.
                    self.assertEqual(os.path.dirname(argv[0]), paths["bindir"])
                    # The scratch broker.toml run.sh copies from the candidate.
                    os.makedirs(os.path.dirname(env["BLUT_BROKER_CONFIG"]), exist_ok=True)
                    shutil.copy(self.CANDIDATE, env["BLUT_BROKER_CONFIG"])
                    got = self.chain(os.path.basename(argv[0]), env, paths)
                    self.assertEqual((self.flag(got, "--class"), self.flag(got, "--needs")), expect[sub["id"]])
                    self.assertEqual("--supersede" in got, sub["generation"] is not None)

class MetricsReadTheSamplerTest(unittest.TestCase):
    """metrics() must read the field names sample.py actually writes.

    Until 2026-12-18 it looked for `SwapTotal`/`SwapFree` while the sampler
    writes `SwapTotal_kb`/`SwapFree_kb`, so swap_used_peak_kb was always null
    and verdict.py refused every run. Build the samples with the sampler's own
    parser so a rename on either side fails here.
    """

    def test_swap_used_peak_comes_from_sampler_meminfo(self):
        sample = load_module("resp_sample", os.path.join(HERE, "..", "scripts", "responsiveness", "sample.py"))
        bakeoff = load_module("bakeoff_metrics", os.path.join(BAKEOFF, "bakeoff.py"))
        with tempfile.TemporaryDirectory() as d:
            lines = []
            for i, free in enumerate((900, 700)):
                mi = sample.parse_meminfo(f"MemTotal: 4000 kB\nMemAvailable: 3000 kB\nSwapTotal: 1000 kB\nSwapFree: {free} kB\n")
                lines.append({"schema": "blut.resp-sample/v1", "seq": i, "t_unix_ms": 1000 + i, "meminfo": mi, "vmstat": {}})
            with open(os.path.join(d, "samples.jsonl"), "w") as f:
                f.writelines(json.dumps(x) + "\n" for x in lines)
            with open(os.path.join(d, "phases.jsonl"), "w") as f:
                f.write(json.dumps({"schema": "blut.resp-phase/v1", "phase": "L", "kind": "present", "gate": True,
                                    "start_unix_ms": 1000, "end_unix_ms": 1001, "flips": [], "aborted": None}) + "\n")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                bakeoff.main(["metrics", "--run", d, "--phase", "L"])
            with open(os.path.join(d, "metrics.json")) as f:
                m = json.load(f)
            self.assertEqual(m["swap_used_peak_kb"], 300)


class PlantedOomKills(unittest.TestCase):
    """metrics() counts the OOM kills the kernel made in the planted hog's
    unit (oom_kill_planted), so verdict.py's oom_outside_jobs is every other
    kill. One OOM in a unit with OOMPolicy=kill kills all its processes and
    /proc/vmstat counts each (the ci4s run of 2026-12-31: 5 per hog). A kill
    it cannot place in the hog's unit stays outside (fails closed)."""

    UCG = "/user.slice/user-1000.slice/user@1000.service"

    def job(self, sub, start, end, exit_code=0, expect="same", slice_="ci.slice"):
        return {
            "schema": "blut.bakeoff-job/v1", "sub": sub, "job": sub, "project": "p", "arm": "B",
            "submit_unix_ms": start, "start_unix_ms": start, "end_unix_ms": end, "exit": exit_code,
            "expect": expect, "unit": f"blut-{sub}.service", "cgroup": f"{self.UCG}/{slice_}/blut-{sub}.service",
        }

    def hog(self, start=1500, end=2500):
        return self.job("h1", start, end, exit_code=1, expect="oom_under_blut")

    def sample(self, t, vm, ci, app=0, units=None):
        cg = {"ci.slice": {"memory_events": {"oom_kill": ci}}, "app.slice": {"memory_events": {"oom_kill": app}}}
        if units is not None:
            cg["ci.slice"]["unit_oom_kills"] = units
        return {"schema": "blut.resp-sample/v1", "seq": t, "t_unix_ms": t, "vmstat": {"oom_kill": vm}, "cgroups": cg}

    def metrics(self, samples, jobs):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "samples.jsonl"), "w") as f:
                f.writelines(json.dumps(x) + "\n" for x in samples)
            with open(os.path.join(d, "jobs.jsonl"), "w") as f:
                f.writelines(json.dumps(x) + "\n" for x in jobs)
            with open(os.path.join(d, "phases.jsonl"), "w") as f:
                f.write(json.dumps({"schema": "blut.resp-phase/v1", "phase": "L", "kind": "load", "gate": True,
                                    "start_unix_ms": 0, "end_unix_ms": 10_000, "flips": [], "aborted": None}) + "\n")
            code, _, err = call(bakeoff, ["metrics", "--run", d, "--phase", "L"])
            self.assertEqual(code, 0, err)
            with open(os.path.join(d, "metrics.json")) as f:
                return json.load(f)

    def outside(self, m):
        return m["oom_kill_delta"] - m["oom_kill_planted"]

    def test_a_group_kill_in_the_hogs_unit_is_all_the_hogs(self):
        s = [self.sample(1000, 19, 0), self.sample(2000, 19, 0), self.sample(3000, 24, 5), self.sample(4000, 24, 5)]
        m = self.metrics(s, [self.hog(), self.job("a1", 3500, 9000)])
        self.assertEqual((m["oom_kill_delta"], m["oom_kill_planted"]), (5, 5))
        self.assertEqual(self.outside(m), 0)

    def test_a_kill_in_another_slice_at_the_same_moment_counts(self):
        s = [self.sample(2000, 19, 0), self.sample(3000, 25, 5, app=1)]
        m = self.metrics(s, [self.hog()])
        self.assertEqual(self.outside(m), 1)

    def test_a_kill_in_the_slice_outside_the_hogs_life_counts(self):
        s = [self.sample(2000, 0, 0), self.sample(3000, 5, 5), self.sample(5000, 6, 6)]
        m = self.metrics(s, [self.hog(), self.job("a1", 1000, 9000)])
        # a1 shares the hog's interval, so nothing there is placed (the
        # samples name no units); the later kill is not the hog's either.
        self.assertEqual(self.outside(m), 6)
        m = self.metrics(s, [self.hog()])
        self.assertEqual((m["oom_kill_planted"], self.outside(m)), (5, 1))

    def test_a_hog_that_lived_never_has_its_kills_subtracted(self):
        hog = dict(self.hog(), exit=0)
        s = [self.sample(2000, 0, 0), self.sample(3000, 5, 5)]
        self.assertEqual(self.outside(self.metrics(s, [hog])), 5)

    def test_unit_counts_place_a_neighbours_kill_outside(self):
        # a1 runs beside the hog in ci.slice and loses one process itself.
        before = {"blut-a1.service": 0, "blut-h1.service": 0}
        after = {"blut-a1.service": 1}
        s = [self.sample(2000, 0, 0, units=before), self.sample(3000, 6, 6, units=after)]
        m = self.metrics(s, [self.hog(), self.job("a1", 1000, 9000)])
        self.assertEqual((m["oom_kill_planted"], self.outside(m)), (5, 1))

    def test_a_neighbour_that_vanished_with_the_hog_is_not_placed(self):
        # a1's unit ended inside the same interval: its last kills can no
        # longer be read, so the slice's kills stay outside.
        before = {"blut-a1.service": 0, "blut-h1.service": 0}
        s = [self.sample(2000, 0, 0, units=before), self.sample(3000, 6, 6, units={})]
        m = self.metrics(s, [self.hog(), self.job("a1", 1000, 2800)])
        self.assertEqual((m["oom_kill_planted"], self.outside(m)), (0, 6))

    def test_a_unit_not_in_the_run_beside_the_hog_is_not_placed(self):
        before = {"stranger.service": 0, "blut-h1.service": 0}
        s = [self.sample(2000, 0, 0, units=before), self.sample(3000, 6, 6, units={})]
        m = self.metrics(s, [self.hog()])
        self.assertEqual(self.outside(m), 6)

    def test_an_unsampled_slice_is_not_placed(self):
        s = [self.sample(2000, 0, 0), self.sample(3000, 5, 5)]
        hog = self.job("h1", 1500, 2500, exit_code=1, expect="oom_under_blut", slice_="other.slice")
        self.assertEqual(self.outside(self.metrics(s, [hog])), 5)

    def test_the_sampler_records_each_units_kills(self):
        with tempfile.TemporaryDirectory() as root:
            for unit, kills in (("blut-a.service", 0), ("blut-b.service", 3)):
                os.makedirs(os.path.join(root, unit))
                with open(os.path.join(root, unit, "memory.events"), "w") as f:
                    f.write(f"low 0\nhigh 0\nmax 2\noom 1\noom_kill {kills}\noom_group_kill 1\n")
            with open(os.path.join(root, "memory.events"), "w") as f:
                f.write("oom_kill 3\n")
            self.assertEqual(resp_sample.unit_oom_kills(root), {"blut-a.service": 0, "blut-b.service": 3})
            self.assertEqual(resp_sample.unit_oom_kills(os.path.join(root, "gone")), {})



# ---------------------------------------------------------------- participation (PT-PROOF)

RESP = os.path.join(HERE, "..", "scripts", "responsiveness")
frametime = load_module("frametime", os.path.join(RESP, "frametime.py"))
participation = load_module("participation", os.path.join(BAKEOFF, "participation.py"))
resp_sample = load_module("resp_sample_limits", os.path.join(RESP, "sample.py"))


class FrameTime(unittest.TestCase):
    """The scripted renderer's pacing model and its files."""

    def test_a_frame_ready_by_its_deadline_misses_nothing(self):
        self.assertEqual(frametime.step(0.9, 1.0, 1.0), (0, 1.0))
        self.assertEqual(frametime.step(1.0, 1.0, 1.0), (0, 1.0))

    def test_a_late_frame_misses_every_deadline_it_passed(self):
        # Due at 1.0, ready at 2.5: deadlines 1.0 and 2.0 showed the old frame.
        self.assertEqual(frametime.step(2.5, 1.0, 1.0), (2, 3.0))
        self.assertEqual(frametime.step(1.01, 1.0, 1.0), (1, 2.0))

    def test_a_short_run_writes_a_valid_file_and_folds_per_phase(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "ft.jsonl")
            code, _, err = call(frametime, ["run", "--hz", "60", "--duration", "1.5", "--work-iters", "100", "--out", out])
            self.assertEqual(code, 0, err)
            self.assertEqual(call(frametime, ["check", out])[0], 0)
            header, windows = frametime.read(out)
            self.assertEqual(header["hz"], 60.0)
            self.assertGreaterEqual(len(windows), 1)
            frames = sum(len(w["frames_ms"]) for w in windows)
            self.assertGreater(frames, 50)  # 60 Hz for 1.5 s
            t = [w["t_unix_ms"] for w in windows]
            with open(os.path.join(d, "phases.jsonl"), "w") as f:
                f.write(json.dumps({"phase": "A", "start_unix_ms": t[0] - 5000, "end_unix_ms": t[-1]}) + "\n")
                f.write(json.dumps({"phase": "L", "start_unix_ms": t[-1] + 1, "end_unix_ms": t[-1] + 2}) + "\n")
            s = frametime.summarize(out, os.path.join(d, "phases.jsonl"))
            self.assertEqual(s["phases"]["A"]["windows"], len(windows))
            self.assertEqual(s["phases"]["L"]["frames"], 0)
            self.assertIsNotNone(s["phases"]["A"]["p99_ms"])

    def test_a_bad_file_exits_2(self):
        with tempfile.TemporaryDirectory() as d:
            bad = os.path.join(d, "bad.jsonl")
            with open(bad, "w") as f:
                f.write(json.dumps({"schema": frametime.SCHEMA, "kind": "window", "seq": 1}) + "\n")
            self.assertEqual(call(frametime, ["check", bad])[0], 2)


class SamplerLimits(unittest.TestCase):
    """sample.py reads the tightest cap on a slice's whole path."""

    def test_the_tightest_cap_on_the_path_wins(self):
        with tempfile.TemporaryDirectory() as root:
            parent = os.path.join(root, "blut.slice")
            child = os.path.join(parent, "blut-ci.slice")
            os.makedirs(child)
            for path, cpu, high, mmax in ((root, "max 100000", "max", "max"), (parent, "1200000 100000", "6442450944", "max"),
                                          (child, "max 100000", "max", "8589934592")):
                for name, value in (("cpu.max", cpu), ("memory.high", high), ("memory.max", mmax)):
                    with open(os.path.join(path, name), "w") as f:
                        f.write(value + "\n")
            lim = resp_sample.effective_limits(root, "blut.slice/blut-ci.slice")
            self.assertEqual(lim, {"cpu_max_cores": 12.0, "memory_high_bytes": 6442450944, "memory_max_bytes": 8589934592,
                                   "cpus_allowed": None})
            self.assertEqual(resp_sample.effective_limits(root, "other.slice")["cpu_max_cores"], None)

    def test_a_cpu_pin_is_fewer_cpus_than_the_user_manager_has(self):
        """PT-PIN: ``cpuset.cpus.effective`` of the slice, against the user
        manager's own; none when it has them all or the controller is not
        there."""
        self.assertEqual(resp_sample.parse_cpu_list("0-15,16,28-31\n"), 21)
        self.assertEqual(resp_sample.parse_cpu_list("\n"), 0)
        for bad in ("a-b", "3-1"):
            with self.assertRaises(resp_sample.InputError):
                resp_sample.parse_cpu_list(bad)
        with tempfile.TemporaryDirectory() as root:
            child = os.path.join(root, "blut.slice", "blut-ci.slice")
            os.makedirs(child)
            self.assertIsNone(resp_sample.effective_limits(root, "blut.slice/blut-ci.slice")["cpus_allowed"])
            for path, cpus in ((root, "0-31"), (child, "16-31")):
                with open(os.path.join(path, "cpuset.cpus.effective"), "w") as f:
                    f.write(cpus + "\n")
            self.assertEqual(resp_sample.effective_limits(root, "blut.slice/blut-ci.slice")["cpus_allowed"], 16)
            with open(os.path.join(child, "cpuset.cpus.effective"), "w") as f:
                f.write("0-31\n")
            self.assertIsNone(resp_sample.effective_limits(root, "blut.slice/blut-ci.slice")["cpus_allowed"])


@unittest.skipIf(tomllib is None, "needs Python 3.11+")
class Participation(unittest.TestCase):
    """participation.py judges present and away runs, and fails closed."""

    CPUS = 32

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def sched(self, name):
        return os.path.join(BAKEOFF, f"schedule-{name}.toml")

    def make_run(self, name, rep, profile, *, idle_ms=6.9, load_ms=6.9, idle_missed=0, load_missed=0,
                 busy=0.97, cores=12.0, mem=None, state=None, smoke=False, sched_sha=None, cpus=None,
                 pinned=None, avail_kb=20 * 1024 * 1024):
        cpus = cpus or self.CPUS
        d = os.path.join(self.tmp.name, f"{name}-r{rep}")
        os.makedirs(d)
        with open(self.sched(profile), "rb") as f:
            sha = sched_sha or hashlib.sha256(f.read()).hexdigest()
        a0, a1, l0, l1 = 1_000_000, 1_120_000, 1_120_001, 1_900_000
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump({"host_cpus": cpus, "bakeoff": {"arm": "B", "rep": rep, "smoke": smoke, "schedule_sha256": sha}}, f)
        with open(os.path.join(d, "phases.jsonl"), "w") as f:
            for ph, s, e in (("A", a0, a1), ("L", l0, l1)):
                f.write(json.dumps({"schema": "blut.resp-phase/v1", "phase": ph, "start_unix_ms": s, "end_unix_ms": e}) + "\n")
        with open(os.path.join(d, "broker.toml"), "w") as f:
            f.write('[queue.slices]\nci = "ci.slice"\nbatch = "ci.slice"\n')
        with open(os.path.join(d, "frametime.jsonl"), "w") as f:
            f.write(json.dumps({"schema": frametime.SCHEMA, "kind": "header", "id": "t", "hz": 144.0, "period_ms": 6.94,
                                "work_fraction": 0.5, "work_iters": 1, "work_cal_ms": 3.5, "t_unix_ms": a0}) + "\n")
            for i, t in enumerate(range(a0 + 1000, l1, 1000)):
                ms, missed = (idle_ms, idle_missed) if t <= a1 else (load_ms, load_missed)
                f.write(json.dumps({"schema": frametime.SCHEMA, "kind": "window", "seq": i + 1, "t_unix_ms": t,
                                    "frames_ms": [ms] * 144, "deadlines": 144 + missed, "missed": missed,
                                    "wake_late_max_ms": 0.1}) + "\n")
        state = state or profile
        with open(os.path.join(d, "samples.jsonl"), "w") as f:
            b = tot = 0
            for i, t in enumerate(range(a0, l1, 1000)):
                lim = {"cpu_max_cores": cores, "memory_high_bytes": mem, "memory_max_bytes": None,
                       "cpus_allowed": pinned}
                line = {"schema": "blut.resp-sample/v1", "seq": i, "t_unix_ms": t,
                        "stat": {"busy": b, "total": tot},
                        "presence": {"override": {"state": state}},
                        "cgroups": {"ci.slice": {"limits": lim}}}
                if avail_kb is not None:
                    line["meminfo"] = {"MemTotal_kb": 64 * 1024 * 1024, "MemAvailable_kb": avail_kb}
                f.write(json.dumps(line) + "\n")
                b += int(busy * 100 * cpus)
                tot += 100 * cpus
        with open(os.path.join(d, "jobs.jsonl"), "w") as f:
            with open(os.path.join(RESP, "trace-ci13.jsonl")) as tf:
                for line in tf:
                    job = json.loads(line)
                    f.write(json.dumps({"job": job["job"], "submit_unix_ms": l0 + int(job["arrival_s"] * 500)}) + "\n")
        return d

    def judge(self, profile, runs, *extra):
        out = os.path.join(self.tmp.name, "verdict.json")
        code, stdout, err = call(participation, ["--schedule", self.sched(profile), "--runs", *runs, "--out", out, *extra])
        v: Any = None  # the verdict's JSON; None when none was written
        if os.path.exists(out):
            with open(out) as f:
                v = json.load(f)
            os.remove(out)
        return code, v, err

    def present(self, **kw):
        return [self.make_run("p", r, "present", **kw) for r in (1, 2)]

    def test_the_committed_criteria_have_a_participation_section(self):
        crit = participation.load_criteria(CRITERIA)
        self.assertEqual(crit["min_reps"], 2)
        self.assertEqual(crit["present"]["memory_available_min_bytes"], 4 * 1024**3)
        verdict.load_criteria(CRITERIA)  # verdict.py still accepts the file

    def test_an_unknown_participation_key_is_refused(self):
        with open(CRITERIA) as f:
            text = f.read()
        path = os.path.join(self.tmp.name, "c.toml")
        with open(path, "w") as f:
            f.write(text.replace("ramp_s = 10", "ramp_s = 10\nfps_bonus = 1"))
        with self.assertRaisesRegex(participation.InputError, "fps_bonus"):
            participation.load_criteria(path)

    def test_smooth_frames_with_the_cap_in_force_pass(self):
        code, v, err = self.judge("present", self.present(load_ms=7.2))
        self.assertEqual(code, 0, err)
        self.assertEqual(v["overall"], "PASS")

    def test_stuttering_frames_fail(self):
        code, v, _ = self.judge("present", self.present(load_ms=12.0))
        self.assertEqual(code, 1)
        self.assertEqual(v["overall"], "FAIL")
        self.assertIn("frame time p50", v["runs"][0]["problems"][0])

    def test_missed_frames_under_load_fail(self):
        code, v, _ = self.judge("present", self.present(load_missed=5))
        self.assertEqual(code, 1)
        self.assertTrue(any("missed frames" in p for p in v["runs"][0]["problems"]))

    def test_no_cpu_cap_on_blut_slice_fails(self):
        code, v, _ = self.judge("present", self.present(cores=None))
        self.assertEqual(code, 1)
        self.assertTrue(any("CPU cap None" in p for p in v["runs"][0]["problems"]))

    def test_a_cap_looser_than_the_profile_fails(self):
        code, v, _ = self.judge("present", self.present(cores=16.0))
        self.assertEqual(code, 1)

    def test_present_needs_no_memory_cap_but_keeps_memory_free(self):
        # P15: present admits by what is free less its ram_reserve, so the
        # owner's own MemoryHigh (40G on ci.slice) or none at all passes...
        for mem in (None, 40 * 1024**3):
            code, v, err = self.judge("present", [self.make_run(f"m{mem}", r, "present", mem=mem) for r in (1, 2)])
            self.assertEqual(code, 0, err)
        # ...but the desktop must have kept its free memory.
        code, v, _ = self.judge("present", [self.make_run("low", r, "present", avail_kb=3 * 1024 * 1024) for r in (1, 2)])
        self.assertEqual(code, 1)
        self.assertTrue(any("free memory below 4G" in p for p in v["runs"][0]["problems"]), v["runs"][0]["problems"])
        # A sample that did not read it proves nothing (fails closed).
        code, v, _ = self.judge("present", [self.make_run("none", r, "present", avail_kb=None) for r in (1, 2)])
        self.assertEqual(code, 1)
        self.assertTrue(any("no MemAvailable" in p for p in v["runs"][0]["problems"]))

    def test_presence_not_forced_fails(self):
        code, v, _ = self.judge("present", self.present(state="away"))
        self.assertEqual(code, 1)
        self.assertTrue(any("presence forced" in p for p in v["runs"][0]["problems"]))

    def test_a_stuttering_idle_baseline_exits_2(self):
        code, v, err = self.judge("present", self.present(idle_missed=10))
        self.assertEqual(code, 2)
        self.assertIn("not quiet", err)

    def test_too_few_repetitions_exit_2(self):
        code, _, err = self.judge("present", self.present()[:1])
        self.assertEqual(code, 2)
        self.assertIn("criteria need 2", err)

    def test_a_run_of_another_schedule_exits_2(self):
        runs = [self.make_run("o", 1, "present", sched_sha="0" * 64), self.make_run("o", 2, "present")]
        code, _, err = self.judge("present", runs)
        self.assertEqual(code, 2)
        self.assertIn("another schedule", err)

    def test_a_smoke_run_is_never_a_verdict(self):
        runs = [self.make_run("s", 1, "present", smoke=True)]
        code, _, err = self.judge("present", runs)
        self.assertEqual(code, 2)
        code, v, err = self.judge("present", runs, "--smoke")
        self.assertEqual(code, 0, err)
        self.assertEqual(v["overall"], "SMOKE (PASS; not a verdict)")

    def test_trace13_saturates_this_desktop(self):
        run = {"jobs": []}
        with open(os.path.join(RESP, "trace-ci13.jsonl")) as f:
            for line in f:
                job = json.loads(line)
                run["jobs"].append({"job": job["job"], "submit_unix_ms": int(job["arrival_s"] * 500)})
        sched = bakeoff.load_schedule(self.sched("away"), bakeoff.load_jobs(os.path.join(BAKEOFF, "jobs.toml"))["jobs"])
        spans = participation.saturated(participation.demand_intervals(sched, run), self.CPUS)
        self.assertGreater(sum(e - s for s, e in spans) / 1000, 120)

    def test_saturated_spans(self):
        iv = [(0, 10, 20), (5, 15, 20), (12, 30, 40)]
        self.assertEqual(participation.saturated(iv, 32), [(5, 10), (12, 30)])
        self.assertEqual(participation.saturated(iv, 100), [])

    def test_a_busy_host_under_away_passes(self):
        runs = [self.make_run("a", r, "away", cores=None, mem=None, busy=0.97) for r in (1, 2)]
        code, v, err = self.judge("away", runs)
        self.assertEqual(code, 0, err)
        self.assertGreater(v["runs"][0]["utilisation"]["saturated_s"], 60)

    def test_an_idle_host_with_queued_work_fails(self):
        runs = [self.make_run("a", r, "away", cores=None, mem=None, busy=0.5) for r in (1, 2)]
        code, v, _ = self.judge("away", runs)
        self.assertEqual(code, 1)
        self.assertIn("CPU busy 0.500", v["runs"][0]["problems"][0])

    def test_a_cpu_cap_under_away_fails(self):
        runs = [self.make_run("a", r, "away", cores=8.0, mem=None) for r in (1, 2)]
        code, v, _ = self.judge("away", runs)
        self.assertEqual(code, 1)
        self.assertTrue(any("under away" in p for p in v["runs"][0]["problems"]))

    def test_a_cpu_pin_under_away_fails(self):
        """PT-PIN: away gives every CPU back; a pin left in force fails."""
        runs = [self.make_run("a", r, "away", cores=None, mem=None, pinned=16) for r in (1, 2)]
        code, v, _ = self.judge("away", runs)
        self.assertEqual(code, 1)
        self.assertTrue(any("CPUs pinned to 16 under away" in p for p in v["runs"][0]["problems"]), v)

    def test_a_load_that_never_saturates_exits_2(self):
        runs = [self.make_run("a", r, "away", cores=None, mem=None, cpus=4096) for r in (1, 2)]
        code, _, err = self.judge("away", runs)
        self.assertEqual(code, 2)
        self.assertIn("nothing to judge", err)


class ParticipationSchedules(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.jobs = bakeoff.load_jobs(os.path.join(BAKEOFF, "jobs.toml"))["jobs"]

    def load(self, text):
        path = os.path.join(self.tmp.name, "s.toml")
        with open(path, "w") as f:
            f.write('schema = "blut.bakeoff-schedule/v1"\nname = "t"\nkind = "trace"\n'
                    'trace = "%s"\n' % os.path.join(RESP, "trace-ci13.jsonl") + text)
        return bakeoff.load_schedule(path, self.jobs)

    def test_the_committed_participation_schedules(self):
        for name, profile in (("present", "present"), ("away", "away")):
            s = bakeoff.load_schedule(os.path.join(BAKEOFF, f"schedule-{name}.toml"), self.jobs)
            self.assertEqual((s["arms"], s["profile"]), (["B"], profile))
            self.assertEqual(s["frametime"], {"hz": 144.0, "work_fraction": 0.5})
            self.assertTrue(s["broker_extra"].endswith("broker.participation.toml"))
        self.assertEqual(bakeoff.load_schedule(os.path.join(BAKEOFF, "schedule-trace13.toml"), self.jobs)["arms"], ["W", "B"])

    def test_a_profile_needs_arm_b_alone(self):
        with self.assertRaisesRegex(bakeoff.BakeoffError, "needs arms"):
            self.load('profile = "present"\n')
        with self.assertRaisesRegex(bakeoff.BakeoffError, "profile must be"):
            self.load('arms = ["B"]\nprofile = "gaming"\n')

    def test_bad_frametime_and_arms_are_refused(self):
        with self.assertRaisesRegex(bakeoff.BakeoffError, "unknown key"):
            self.load('[frametime]\nfps = 60\n')
        with self.assertRaisesRegex(bakeoff.BakeoffError, "arms"):
            self.load('arms = ["B", "B"]\n')

    def test_the_overlay_keeps_the_candidate_valid_toml(self):
        with open(os.path.join(BAKEOFF, "broker.candidate.toml")) as a, open(os.path.join(BAKEOFF, "broker.participation.toml")) as b:
            data = tomllib.loads(a.read() + b.read())
        self.assertEqual(data["presence"]["profiles"]["present"]["ram"], "free")
        self.assertEqual(data["presence"]["profiles"]["present"]["ram_reserve"], "8G")
        self.assertIn("away", data["presence"]["profiles"])

    def test_run_sh_gives_the_tick_every_scratch_state_variable(self):
        with open(os.path.join(BAKEOFF, "run.sh")) as f:
            text = f.read()
        block = text.split("local bstate=(", 1)[1].split(")", 1)[0]
        for name in bakeoff.STATE_ENV:
            self.assertIn(f"{name}=$state/{bakeoff.STATE_ENV[name]}", block)

    def test_dry_run_of_present_runs_arm_b_only_and_starts_nothing(self):
        log = os.path.join(self.tmp.name, "calls.log")
        shim = os.path.join(self.tmp.name, "shim")
        with open(shim, "w") as f:
            f.write(f'#!/bin/sh\necho "$0 $*" >> {log}\nexit 97\n')
        os.chmod(shim, 0o755)
        env = dict(os.environ, BLUT_BAKEOFF_SYSTEMD_RUN=shim, BLUT_BAKEOFF_SYSTEMCTL=shim,
                   BLUT_BAKEOFF_PYTHON=sys.executable, TMPDIR=self.tmp.name)
        r = subprocess.run(["bash", os.path.join(BAKEOFF, "run.sh"), "--schedule", os.path.join(BAKEOFF, "schedule-present.toml"),
                            "--dry-run", "--id", "t3"], capture_output=True, text=True, timeout=120, env=env, check=False)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse(os.path.exists(log))
        self.assertIn("repetition 1: arms B\n", r.stdout)
        self.assertIn("repetition 2: arms B\n", r.stdout)
        self.assertNotIn("## arm W", r.stdout)
        self.assertNotIn("warm-up", r.stdout)
        self.assertIn("presence forced to 'present'", r.stdout)
        self.assertIn("frame-time probe at 144 Hz", r.stdout)
        self.assertIn("ci.slice.d/40-blut-participation-*.conf (but another ticking blut's)", r.stdout)
        self.assertIn("blut-presence.timer or .service is active", r.stdout)
        self.assertIn("/ci.slice.d/*.conf sorts after blut's", r.stdout)
        # No arm W to match: the trace's demand is not throttled to the wrappers' slots.
        self.assertIn("## arm B", r.stdout)
        self.assertNotIn("--pool", r.stdout)

    def test_cap_slices_are_the_run_slices_and_their_parents(self):
        broker = {"queue": {"slices": {"ci": "blut-ci.slice", "batch": "blut-batch.slice"}},
                  "presence": {"slice": "mine.slice"}}
        self.assertEqual(bakeoff.cap_slices(broker),
                         ["blut-batch.slice", "blut-ci.slice", "blut.slice", "mine.slice"])
        self.assertEqual(bakeoff.cap_slices({}), [])
        code, out, err = call(bakeoff, ["info", "--jobs", os.path.join(BAKEOFF, "jobs.toml"),
                                        "--schedule", os.path.join(BAKEOFF, "schedule-away.toml")])
        self.assertEqual(code, 0, err)
        self.assertIn("sched_cap_slices=ci.slice\n", out)

    def caps_shell(self, body, active=False):
        """Run run.sh's reset_caps, check_caps and check_presence_timer, with
        ``body``, against temp runtime and persistent control directories, a
        run work directory and a systemctl that logs (and, ``active``, says
        every unit is active)."""
        with open(os.path.join(BAKEOFF, "run.sh")) as f:
            text = f.read()
        funcs = "".join(m.group(0) for m in re.finditer(
            r"(?ms)^(?:reset_caps|check_caps|check_presence_timer|held_elsewhere)\(\) \{\n.*?^\}\n", text))
        funcs += "".join(m.group(0) for m in re.finditer(r"(?m)^(?:now_ms|blut_owner)\(\) \{.*\}\n", text))
        for name in ("reset_caps", "check_caps", "check_presence_timer", "held_elsewhere", "now_ms", "blut_owner"):
            self.assertIn(f"{name}()", funcs)
        control = os.path.join(self.tmp.name, "control")
        pcontrol = os.path.join(self.tmp.name, "pcontrol")
        work = os.path.join(self.tmp.name, "blut-bakeoff-t9")
        log = os.path.join(self.tmp.name, "systemctl.log")
        shim = os.path.join(self.tmp.name, "systemctl")
        with open(shim, "w") as f:
            f.write(f'#!/bin/sh\necho "$*" >> {log}\ncase "$2" in is-active) exit {0 if active else 3} ;; esac\n')
        os.chmod(shim, 0o755)
        props = re.search(r'(?m)^CAP_PROPS="[^"]*"\n', text).group(0)
        self.assertIn("AllowedCPUs", props, "PT-PIN's property is one of the caps")
        script = (
            "set -euo pipefail\nsay() { echo \"run.sh: $*\" >&2; }\n"
            f"SYSTEMCTL={shim} CONTROL={control} PCONTROL={pcontrol} work={work} sched_cap_slices=ci.slice\n"
            + props + funcs + body)
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60, check=False)
        calls = []
        if os.path.exists(log):
            with open(log) as f:
                calls = f.read().splitlines()
        return r, control, calls

    def drop_in(self, directory, slice_, name, text=""):
        os.makedirs(os.path.join(directory, slice_ + ".d"), exist_ok=True)
        path = os.path.join(directory, slice_ + ".d", name)
        with open(path, "w") as f:
            f.write(text)
        return path

    def blut_drop_in(self, slice_, prop, owner):
        """A blut participation drop-in on ``slice_`` naming ``owner``."""
        return self.drop_in(os.path.join(self.tmp.name, "control"), slice_, f"40-blut-participation-{prop}.conf",
                            f"# Do not edit.\n# Owner: {json.dumps(owner)}\n[Slice]\n{prop}=1\n")

    def blut_state(self, name, slice_, lease_ms):
        """A blut state directory whose participation.json holds ``slice_``
        until ``lease_ms``."""
        state = os.path.join(self.tmp.name, name)
        os.makedirs(state, exist_ok=True)
        with open(os.path.join(state, "participation.json"), "w") as f:
            json.dump({"schema": "blut.participation/v1", "slice": slice_, "properties": {"CPUQuota": "1"},
                       "lease_until_unix_ms": lease_ms}, f, indent=2)
        return state

    def test_run_sh_lifts_blut_caps_and_keeps_every_other_drop_in(self):
        control = os.path.join(self.tmp.name, "control")
        self.drop_in(control, "ci.slice", "40-blut-participation-CPUQuota.conf")
        # Not the run's slice: left to the blut that set it.
        other_slice = self.drop_in(control, "blut.slice", "40-blut-participation-MemoryHigh.conf")
        self.drop_in(control, "ci.slice", "10-owner.conf")
        self.drop_in(control, "ci.slice", "50-blut-host.conf")
        # This run's own arm, and a blut that stopped ticking.
        self.blut_drop_in("ci.slice", "IOWeight", os.path.join(self.tmp.name, "blut-bakeoff-t9", "r1-B", "state", "admission"))
        gone = self.blut_state("gone", "ci.slice", 1)
        self.blut_drop_in("ci.slice", "MemoryMax", gone)
        # PT-PIN: a pin left by the present arm is lifted before the away arm.
        self.blut_drop_in("ci.slice", "AllowedCPUs", gone)
        r, control, calls = self.caps_shell("reset_caps r1B\nreset_caps r1B\ncheck_caps r1B\n")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(calls, ["--user daemon-reload"], "one reload, and none with nothing to lift")
        self.assertEqual(sorted(os.listdir(os.path.join(control, "ci.slice.d"))), ["10-owner.conf", "50-blut-host.conf"])
        self.assertTrue(os.path.exists(other_slice), "another slice's is not the run's")

    def test_run_sh_keeps_and_refuses_caps_another_ticking_blut_holds(self):
        installed = self.blut_state("installed", "ci.slice", 10 ** 15)
        held = self.blut_drop_in("ci.slice", "CPUQuota", installed)
        r, _, calls = self.caps_shell("reset_caps r1B\necho reset\ncheck_caps r1B\necho passed\n")
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertEqual(r.stdout, "reset\n")
        self.assertIn("another blut that still ticks", r.stderr)
        self.assertIn(held, r.stderr)
        self.assertTrue(os.path.exists(held), "never removed")
        self.assertEqual(calls, [], "nothing to lift, no reload")

    def test_run_sh_refuses_while_the_presence_timer_runs(self):
        r, _, calls = self.caps_shell("check_presence_timer preflight\necho passed\n")
        self.assertEqual((r.returncode, r.stdout), (0, "passed\n"), r.stderr)
        self.assertIn("--user is-active --quiet blut-presence.timer", calls)
        r, _, _ = self.caps_shell("check_presence_timer preflight\necho passed\n", active=True)
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn("blut-presence.timer is active", r.stderr)

    def test_run_sh_refuses_set_property_caps_on_the_run_slices(self):
        control = os.path.join(self.tmp.name, "control")
        pcontrol = os.path.join(self.tmp.name, "pcontrol")
        os.makedirs(os.path.join(control, "ci.slice.d"))
        self.drop_in(control, "app.slice", "50-CPUWeight.conf", "[Slice]\nCPUWeight=20\n")
        # Sorts before blut's, or sets nothing blut caps: not in the way.
        self.drop_in(pcontrol, "ci.slice", "10-early.conf", "[Slice]\nMemoryHigh=1\n")
        self.drop_in(control, "ci.slice", "50-Delegate.conf", "[Slice]\nDelegate=yes\n")
        r, _, _ = self.caps_shell("check_caps preflight\necho passed\n")
        self.assertEqual((r.returncode, r.stdout), (0, "passed\n"), r.stderr)
        for directory, name, text in (
            (control, "50-MemoryHigh.conf", "[Slice]\nMemoryHigh=40G\n"),
            # set-property without --runtime writes the persistent directory.
            (pcontrol, "50-MemoryHigh.conf", "[Slice]\nMemoryHigh=40G\n"),
            (pcontrol, "override.conf", "[Slice]\nCPUQuota=50%\n"),
            # PT-PIN: set-property AllowedCPUs would pin both arms.
            (control, "50-AllowedCPUs.conf", "[Slice]\nAllowedCPUs=16-31\n"),
            (pcontrol, "50-AllowedCPUs.conf", "[Slice]\nAllowedCPUs=16-31\n"),
        ):
            keep = self.drop_in(directory, "ci.slice", name, text)
            r, _, calls = self.caps_shell("check_caps preflight\necho passed\n")
            self.assertEqual(r.returncode, 3, f"{keep}: {r.stderr}")
            self.assertIn(keep, r.stderr)
            self.assertTrue(os.path.exists(keep), "never removed")
            self.assertEqual(calls, [])
            os.remove(keep)


# ---------------------------------------------------------------- two nodes (PT-PROOF2)

cluster = load_module("cluster", os.path.join(BAKEOFF, "cluster.py"))
LOOPBACK_SSH = os.path.join(BAKEOFF, "loopback-ssh.sh")
SMOKE_TRACE = os.path.join(BAKEOFF, "trace-participation-smoke.jsonl")


@unittest.skipIf(tomllib is None, "needs Python 3.11+")
class TwoNodeSchedules(unittest.TestCase):
    """A [cluster] schedule names its nodes and their profiles, and runs arms B and C only."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.jobs = bakeoff.load_jobs(os.path.join(BAKEOFF, "jobs.toml"))["jobs"]

    def load(self, text, head=None):
        path = os.path.join(self.tmp.name, "s.toml")
        shutil.copy(os.path.join(BAKEOFF, "broker.participation.toml"), os.path.join(self.tmp.name, "extra.toml"))
        head = head if head is not None else 'arms = ["B", "C"]\nbroker_extra = "extra.toml"\n'
        with open(path, "w") as f:
            f.write('schema = "blut.bakeoff-schedule/v1"\nname = "t"\nkind = "trace"\n'
                    f'trace = "{SMOKE_TRACE}"\n' + head + text)
        return bakeoff.load_schedule(path, self.jobs)

    NODES = '[[cluster.node]]\nname = "desk"\nprofile = "present"\n[[cluster.node]]\nname = "spare"\nprofile = "away"\n'

    def test_the_committed_two_node_schedules(self):
        for name in ("schedule-cluster.toml", "schedule-cluster-smoke.toml"):
            s = bakeoff.load_schedule(os.path.join(BAKEOFF, name), self.jobs)
            self.assertEqual(s["arms"], ["B", "C"])
            self.assertIsNone(s["profile"])
            self.assertEqual(s["cluster"], {"placement": "split", "nodes": [
                {"name": "desk", "profile": "present"}, {"name": "spare", "profile": "away"}]})
        self.assertIsNone(bakeoff.load_schedule(os.path.join(BAKEOFF, "schedule-trace13.toml"), self.jobs)["cluster"])

    def test_a_good_cluster_parses(self):
        s = self.load('[cluster]\nplacement = "auto"\n' + self.NODES)
        self.assertEqual(s["cluster"]["placement"], "auto")

    def test_bad_clusters_are_refused(self):
        cases = [
            ('[cluster]\n' + self.NODES, 'arms = ["W", "B"]\nbroker_extra = "extra.toml"\n', "arms"),
            ('', 'arms = ["B", "C"]\nbroker_extra = "extra.toml"\n', "needs \\[cluster\\]"),
            ('[cluster]\n' + self.NODES, 'arms = ["B", "C"]\n', "broker_extra"),
            ('[cluster]\nfoo = 1\n' + self.NODES, None, "unknown key"),
            ('[cluster]\nplacement = "random"\n' + self.NODES, None, "placement"),
            ('[cluster]\n[[cluster.node]]\nname = "desk"\nprofile = "present"\n', None, "at least two"),
            ('[cluster]\n' + self.NODES.replace('"spare"', '"desk"'), None, "duplicate"),
            ('[cluster]\n' + self.NODES.replace('"away"', '"gaming"'), None, "profile must be"),
            ('[cluster]\n' + self.NODES.replace('"spare"', '"Spare box"'), None, "name must match"),
            ('[cluster]\n' + self.NODES + 'ssh = "me@box"\n', None, "unknown key"),
        ]
        for text, head, msg in cases:
            with self.subTest(msg=msg), self.assertRaisesRegex(bakeoff.BakeoffError, msg):
                self.load(text, head)

    def test_a_top_level_profile_is_refused(self):
        with self.assertRaisesRegex(bakeoff.BakeoffError, "profile"):
            self.load('profile = "present"\n[cluster]\n' + self.NODES)


@unittest.skipIf(tomllib is None, "needs Python 3.11+")
class ClusterSetup(unittest.TestCase):
    """cluster-setup gives every node its own state, slices, profile and (arm C) the hosts table."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.rd = os.path.join(self.tmp.name, "r1-C")
        self.blut = os.path.join(self.tmp.name, "bin", "blut")

    def setup(self, arm):
        rd = os.path.join(self.tmp.name, f"r1-{arm}")
        code, out, err = call(bakeoff, ["cluster-setup", "--schedule", os.path.join(BAKEOFF, "schedule-cluster-smoke.toml"),
                                        "--arm", arm, "--run-dir", rd, "--state", os.path.join(rd, "state"),
                                        "--blut", self.blut, "--tag", "T1"])
        self.assertEqual(code, 0, err)
        return rd, out

    def broker(self, state):
        with open(os.path.join(state, "broker.toml"), "rb") as f:
            return tomllib.load(f)

    def env(self, path):
        with open(path) as f:
            return dict(line.split("=", 1) for line in f.read().splitlines())

    def test_arm_c_gives_each_node_its_own_slices_profile_and_state(self):
        rd, out = self.setup("C")
        with open(os.path.join(BAKEOFF, "broker.candidate.toml"), "rb") as f:
            candidate = tomllib.load(f)
        desk, spare = os.path.join(rd, "state"), os.path.join(rd, "nodes", "spare", "state")
        for i, state in ((1, desk), (2, spare)):
            b = self.broker(state)
            self.assertEqual(b["queue"]["slices"], {"ci": f"blutbkoT1n{i}-ci.slice", "batch": f"blutbkoT1n{i}-batch.slice"})
            # Everything else of the candidate is kept, and the profiles are appended.
            self.assertEqual(b["pools"], candidate["pools"])
            self.assertEqual(b["queue"]["class"], candidate["queue"]["class"])
            self.assertEqual(b["presence"]["profiles"]["present"]["cpu"], "40%")
            env = self.env(os.path.join(state, "env"))
            self.assertEqual(set(env), set(bakeoff.STATE_ENV) | {"BLUT_NODE_ID"})
            for name, rel in bakeoff.STATE_ENV.items():
                self.assertEqual(env[name], os.path.join(state, rel))
        self.assertEqual(self.broker(desk)["hosts"], {"spare": {"ssh": "spare", "blut_bin": self.blut}})
        self.assertNotIn("hosts", self.broker(spare))
        self.assertEqual(self.env(os.path.join(desk, "env"))["BLUT_NODE_ID"], "desk")
        self.assertEqual(self.env(os.path.join(rd, "loopback", "spare.env")), self.env(os.path.join(spare, "env")))
        self.assertFalse(os.path.exists(os.path.join(rd, "loopback", "desk.env")))
        with open(os.path.join(rd, "nodes.json")) as f:
            nodes = json.load(f)
        self.assertEqual((nodes["arm"], nodes["placement"]), ("C", "split"))
        self.assertEqual([(n["name"], n["profile"], n["slice"]) for n in nodes["nodes"]],
                         [("desk", "present", "blutbkoT1n1.slice"), ("spare", "away", "blutbkoT1n2.slice")])
        self.assertIn("cluster_n=2\n", out)
        self.assertIn("cluster_name_2=spare\n", out)
        self.assertIn("cluster_profile_1=present\n", out)

    def test_arm_b_is_the_first_node_alone(self):
        rd, out = self.setup("B")
        b = self.broker(os.path.join(rd, "state"))
        self.assertNotIn("hosts", b)
        self.assertEqual(b["queue"]["slices"]["ci"], "blutbkoT1n1-ci.slice")
        self.assertFalse(os.path.exists(os.path.join(rd, "nodes")))
        self.assertFalse(os.path.exists(os.path.join(rd, "loopback")))
        self.assertIn("cluster_n=1\n", out)

    def test_a_tag_that_could_not_name_a_slice_is_refused(self):
        code, _, err = call(bakeoff, ["cluster-setup", "--schedule", os.path.join(BAKEOFF, "schedule-cluster-smoke.toml"),
                                      "--arm", "C", "--run-dir", self.rd, "--state", self.rd + "/s", "--blut", self.blut,
                                      "--tag", "a-b"])
        self.assertEqual(code, 2)
        self.assertIn("--tag", err)

    def test_with_slices_adds_a_missing_table_and_keeps_comments_out_of_it(self):
        text = bakeoff.with_slices('[pools.x]\nslots = 1\n', {"ci": "a-ci.slice"})
        self.assertEqual(tomllib.loads(text), {"pools": {"x": {"slots": 1}}, "queue": {"slices": {"ci": "a-ci.slice"}}})
        text = bakeoff.with_slices('[queue.slices]\n# kept\nci = "ci.slice"\nbatch = "ci.slice"\n\n[queue.class.ci]\ncpu_weight = 20\n',
                                   {"ci": "n-ci.slice"})
        self.assertEqual(tomllib.loads(text)["queue"], {"slices": {"ci": "n-ci.slice"}, "class": {"ci": {"cpu_weight": 20}}})


@unittest.skipIf(tomllib is None, "needs Python 3.11+")
class ClusterPlacement(unittest.TestCase):
    """Arm C's job files say where each job runs; the job directories say where it did."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = os.path.join(self.tmp.name, "load")
        r = subprocess.run([sys.executable, os.path.join(RESP, "load.py"), "emit", "--trace", os.path.join(RESP, "trace-ci13.jsonl"),
                            "--arm", "blut", "--out", self.out, "--scratch", os.path.join(self.tmp.name, "scratch"),
                            "--time-scale", "0.5", "--blut", "/x/blut"], capture_output=True, text=True, timeout=120, check=False)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.nodes = [{"name": "desk", "profile": "present"}, {"name": "spare", "profile": "away"}]

    def job_toml(self, job):
        with open(os.path.join(self.out, "jobs", f"blut-resp-{job}.toml"), "rb") as f:
            return tomllib.load(f)

    def test_split_alternates_and_pins_the_other_node(self):
        where = bakeoff.place_jobs(self.out, {"placement": "split", "nodes": self.nodes})
        self.assertEqual(len(where), 14)
        order = ["p01", "p02", "p03", "p04", "p05", "p06", "p07", "p08", "p09", "p10", "trial", "p11", "p12", "p13"]
        self.assertEqual([where[j] for j in order], ["desk", "spare"] * 7)
        for job, node in where.items():
            launches = {n.get("launch") for n in self.job_toml(job)["node"]}
            self.assertEqual(launches, {None} if node == "desk" else {"ssh:spare"}, job)

    def test_auto_lets_blut_place_every_node(self):
        where = bakeoff.place_jobs(self.out, {"placement": "auto", "nodes": self.nodes})
        self.assertEqual(set(where.values()), {"auto"})
        for job in where:
            self.assertEqual({n.get("launch") for n in self.job_toml(job)["node"]}, {"auto"})

    def job_dir(self, root, name, project, nodes, placed):
        d = os.path.join(root, name)
        os.makedirs(d)
        with open(os.path.join(d, "launch.json"), "w") as f:
            json.dump({"schema": "blut.launch/v1", "ticket": {"project": project}}, f)
        with open(os.path.join(d, "plan.json"), "w") as f:
            json.dump({"name": "dag", "nodes": [{"label": str(i)} for i in range(nodes)], "edges": []}, f)
        with open(os.path.join(d, "status.jsonl"), "w") as f:
            for idx, host in placed.items():
                f.write(json.dumps({"kind": "stage_placed", "node_idx": idx, "target": "ssh", "host": host}) + "\n")
            f.write(json.dumps({"kind": "stage_placed", "node_idx": 9, "target": "local"}) + "\n")

    def test_ran_on_reads_the_submitters_job_directories(self):
        root = os.path.join(self.tmp.name, "jobs")
        self.job_dir(root, "j1", "p01", 2, {})
        self.job_dir(root, "j2", "p02", 2, {0: "spare", 1: "spare"})
        self.job_dir(root, "j3", "p03", 2, {1: "spare"})
        self.assertEqual(bakeoff.ran_on(root, "desk"), {"p01": ["desk"], "p02": ["spare"], "p03": ["desk", "spare"]})
        self.job_dir(root, "j4", "p03", 1, {})
        with self.assertRaisesRegex(bakeoff.BakeoffError, "two jobs of project"):
            bakeoff.ran_on(root, "desk")


class LoopbackSsh(unittest.TestCase):
    """loopback-ssh.sh runs the remote command with the named node's state, and nothing else."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        with open(os.path.join(self.tmp.name, "spare.env"), "w") as f:
            f.write("BLUT_NODE_ID=spare\nBLUT_BROKER_CONFIG=/scratch/spare/broker.toml\n")

    def ssh(self, *argv, loopback=True):
        env = dict(os.environ, BLUT_NODE_ID="desk", BLUT_BROKER_CONFIG="/scratch/desk/broker.toml")
        if loopback:
            env["BLUT_BAKEOFF_LOOPBACK"] = self.tmp.name
        else:
            env.pop("BLUT_BAKEOFF_LOOPBACK", None)
        return subprocess.run([LOOPBACK_SSH, *argv], capture_output=True, text=True, timeout=30, env=env, check=False)

    def test_the_command_runs_in_the_nodes_state(self):
        # The argument shape of blut's ssh transport: options, destination, --, one quoted command line.
        r = self.ssh("-o", "BatchMode=yes", "-T", "spare", "--", "'sh' '-c' 'echo $BLUT_NODE_ID $BLUT_BROKER_CONFIG; exit 7'")
        self.assertEqual(r.returncode, 7, r.stderr)
        self.assertEqual(r.stdout, "spare /scratch/spare/broker.toml\n")

    def test_a_user_in_the_destination_is_dropped(self):
        r = self.ssh("me@spare", "--", "echo $BLUT_NODE_ID")
        self.assertEqual((r.returncode, r.stdout), (0, "spare\n"))

    def test_an_unknown_node_or_no_loopback_never_runs_here(self):
        for argv, loopback in ((("desk", "--", "echo ran"), True), (("spare", "--", "echo ran"), False),
                               (("../spare", "--", "echo ran"), True), (("spare",), True)):
            with self.subTest(argv=argv, loopback=loopback):
                r = self.ssh(*argv, loopback=loopback)
                self.assertEqual(r.returncode, 255)
                self.assertNotIn("ran", r.stdout)


@unittest.skipIf(tomllib is None, "needs Python 3.11+")
class ClusterJudge(unittest.TestCase):
    """cluster.py judges one node against two: makespan, per-job completion, and fails closed."""

    JOBS = ("a", "b", "c", "d")

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.schedule = os.path.join(BAKEOFF, "schedule-cluster-smoke.toml")

    def sched_sha(self, path=None):
        with open(path or self.schedule, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()

    def make_run(self, arm, rep, secs, *, ran_on=None, exits=None, profiles=None, smoke=False, sha=None,
                 unfinished=None, truncate=False, meta_arm=None):
        """A run directory: job i submitted at 1000 s + i, taking secs[job] seconds."""
        d = os.path.join(self.tmp.name, f"r{rep}-{arm}")
        os.makedirs(d)
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump({"bakeoff": {"arm": meta_arm or arm, "rep": rep, "smoke": smoke, "schedule": "schedule-cluster-smoke.toml",
                                   "schedule_sha256": sha or self.sched_sha()}}, f)
        names = ["desk", "spare"] if arm == "C" else ["desk"]
        profiles = profiles or {"desk": "present", "spare": "away"}
        with open(os.path.join(d, "nodes.json"), "w") as f:
            json.dump({"schema": bakeoff.NODES_SCHEMA, "arm": arm, "placement": "split" if arm == "C" else "local",
                       "nodes": [{"name": n, "participation": {"profile": profiles[n]}} for n in names]}, f)
        assigned = {j: ("desk", "spare")[i % 2] for i, j in enumerate(self.JOBS)} if arm == "C" else {}
        lines = []
        for i, job in enumerate(self.JOBS):
            submit = 1_000_000 + i * 1000
            where = (ran_on or {}).get(job) or ([assigned[job]] if arm == "C" else ["desk"])
            lines.append(json.dumps({"schema": "blut.bakeoff-job/v1", "kind": "trace", "arm": arm, "job": job, "sub": job,
                                     "project": job, "submit_unix_ms": submit, "end_unix_ms": submit + int(secs[job] * 1000),
                                     "exit": (exits or {}).get(job, 0), "timed_out": job == unfinished,
                                     "assigned": assigned.get(job), "ran_on": where}))
        text = "\n".join(lines) + "\n"
        if truncate:
            text = text[:-20]
        with open(os.path.join(d, "jobs.jsonl"), "w") as f:
            f.write(text)
        return d

    def judge(self, ones, twos, *extra, schedule=None, criteria=CRITERIA):
        out = os.path.join(self.tmp.name, "verdict.json")
        if os.path.exists(out):
            os.remove(out)
        code, stdout, err = call(cluster, ["--criteria", criteria, "--schedule", schedule or self.schedule,
                                           "--one", *ones, "--two", *twos, "--out", out, *extra])
        v: Any = None  # the verdict's JSON; None when none was written
        if os.path.exists(out):
            with open(out) as f:
                v = json.load(f)
        return code, v, stdout + err

    SLOW = {"a": 200, "b": 205, "c": 210, "d": 215}
    FAST = {"a": 100, "b": 104, "c": 108, "d": 112}

    def arms(self, one=None, two=None, **kw):
        ones = [self.make_run("B", r, one or self.SLOW) for r in (1, 2)]
        twos = [self.make_run("C", r, two or self.FAST, **kw) for r in (1, 2)]
        return ones, twos

    def test_the_committed_criteria_have_a_cluster_section(self):
        crit = cluster.load_criteria(CRITERIA)
        self.assertEqual(crit["strict_win"], ["makespan_s", "completion_p95_s"])
        self.assertEqual(crit["min_reps"], 2)

    def test_spreading_that_finishes_sooner_is_better(self):
        code, v, out = self.judge(*self.arms())
        self.assertEqual(code, 0, out)
        self.assertEqual(v["verdict"], "BETTER")
        self.assertEqual(v["criteria"]["spread"]["nodes_used"], ["desk", "spare"])
        self.assertEqual(v["criteria"]["throughput"]["metrics"]["makespan_s"]["one"], 218.0)
        self.assertEqual(v["criteria"]["throughput"]["metrics"]["makespan_s"]["two"], 115.0)
        self.assertEqual([j["ran_on"] for j in v["criteria"]["per_job"]["jobs"]], [["desk"], ["spare"], ["desk"], ["spare"]])
        self.assertIn("| b | 205 | 104 | spare |", out)

    def test_the_same_speed_is_no_difference(self):
        code, v, _ = self.judge(*self.arms(two=self.SLOW))
        self.assertEqual((code, v["verdict"]), (1, "NO DIFFERENCE"))

    def test_a_correctness_loss_is_worse_even_when_faster(self):
        code, v, _ = self.judge(*self.arms(exits={"c": 1}))
        self.assertEqual((code, v["verdict"]), (1, "WORSE"))
        self.assertEqual(v["criteria"]["correctness"]["differences"], ["c exited [0, 1]"])

    def test_a_job_that_left_its_pinned_node_is_worse(self):
        code, v, _ = self.judge(*self.arms(ran_on={"b": ["desk"]}))
        self.assertEqual((code, v["verdict"]), (1, "WORSE"))
        self.assertIn("b pinned to spare ran on ['desk']", v["criteria"]["spread"]["misplaced"][0])

    def test_one_starved_job_is_worse_even_with_a_shorter_makespan(self):
        two = dict(self.FAST, a=260)
        code, v, _ = self.judge(*self.arms(two=two))
        self.assertEqual((code, v["verdict"]), (1, "WORSE"))
        self.assertEqual(v["criteria"]["per_job"]["slower"], ["a"])

    def test_an_unused_cluster_is_never_better(self):
        # placement auto that kept every job on the submitter: faster (here) but not spread.
        sched = os.path.join(self.tmp.name, "auto.toml")
        with open(self.schedule) as f:
            text = f.read().replace('placement = "split"', 'placement = "auto"')
        with open(sched, "w") as f:
            f.write(text)
        shutil.copy(os.path.join(BAKEOFF, "trace-participation-smoke.jsonl"), self.tmp.name)
        shutil.copy(os.path.join(BAKEOFF, "broker.participation.toml"), self.tmp.name)
        sha = self.sched_sha(sched)
        ones = [self.make_run("B", r, self.SLOW, sha=sha) for r in (1, 2)]
        twos = [self.make_run("C", r, self.FAST, sha=sha, ran_on={j: ["desk"] for j in self.JOBS}) for r in (1, 2)]
        code, v, _ = self.judge(ones, twos, schedule=sched)
        self.assertEqual((code, v["verdict"]), (1, "NO DIFFERENCE"))
        self.assertFalse(v["criteria"]["spread"]["cluster_used"])

    def test_fails_closed(self):
        cases = {
            "profile": dict(profiles={"desk": "present", "spare": "present"}),
            "did not finish": dict(unfinished="b"),
            "truncated": dict(truncate=True),
            "another schedule": dict(sha="0" * 64),
            "given as arm": dict(meta_arm="B"),
            "SMOKE": dict(smoke=True),
        }
        for msg, kw in cases.items():
            with self.subTest(msg=msg):
                shutil.rmtree(self.tmp.name)
                os.makedirs(self.tmp.name)
                code, v, out = self.judge(*self.arms(**kw))
                self.assertEqual(code, 2, out)
                self.assertIn(msg, out)
                self.assertIsNone(v)

    def test_an_arm_b_job_on_another_node_exits_2(self):
        ones = [self.make_run("B", r, self.SLOW, ran_on={"a": ["spare"]}) for r in (1, 2)]
        twos = [self.make_run("C", r, self.FAST) for r in (1, 2)]
        code, _, out = self.judge(ones, twos)
        self.assertEqual(code, 2)
        self.assertIn("not on desk alone", out)

    def test_too_few_repetitions_exit_2(self):
        code, _, out = self.judge([self.make_run("B", 1, self.SLOW)], [self.make_run("C", 1, self.FAST)])
        self.assertEqual(code, 2)
        self.assertIn("repetition", out)

    def test_a_smoke_run_is_never_a_verdict(self):
        code, v, _ = self.judge([self.make_run("B", 1, self.SLOW, smoke=True)], [self.make_run("C", 1, self.FAST, smoke=True)], "--smoke")
        self.assertEqual(code, 0)
        self.assertEqual(v["verdict"], "SMOKE (BETTER; not a verdict)")

    def test_an_unknown_cluster_criterion_is_refused(self):
        crit = os.path.join(self.tmp.name, "criteria.toml")
        with open(CRITERIA) as f:
            text = f.read()
        with open(crit, "w") as f:
            f.write(text.replace("[cluster]\n", "[cluster]\nspeedup_min = 2\n"))
        code, _, out = self.judge(*self.arms(), criteria=crit)
        self.assertEqual(code, 2)
        self.assertIn("unknown key", out)
        # verdict.py still reads the committed criteria with [cluster] in it.
        self.assertIsNotNone(verdict.load_criteria(CRITERIA))


class ClusterDryRun(unittest.TestCase):
    """run.sh --dry-run of a two-node schedule: arms B and C get the same jobs, split over the nodes."""

    def test_both_arms_launch_the_same_jobs_and_nothing_starts(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = os.path.join(tmp, "calls.log")
            shim = os.path.join(tmp, "shim")
            with open(shim, "w") as f:
                f.write(f'#!/bin/sh\necho "$0 $*" >> {log}\nexit 97\n')
            os.chmod(shim, 0o755)
            env = dict(os.environ, BLUT_BAKEOFF_SYSTEMD_RUN=shim, BLUT_BAKEOFF_SYSTEMCTL=shim,
                       BLUT_BAKEOFF_PYTHON=sys.executable, TMPDIR=tmp)
            r = subprocess.run(["bash", os.path.join(BAKEOFF, "run.sh"), "--schedule", os.path.join(BAKEOFF, "schedule-cluster.toml"),
                                "--dry-run", "--id", "t4"], capture_output=True, text=True, timeout=120, env=env, check=False)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertFalse(os.path.exists(log), "a dry run started a host program")
        self.assertIn("repetition 1: arms B C\n", r.stdout)
        self.assertIn("repetition 2: arms C B\n", r.stdout)
        self.assertNotIn("warm-up", r.stdout)
        self.assertIn("judged by cluster.py", r.stdout)
        b = r.stdout.split("## arm B", 1)[1].split("## arm C", 1)[0]
        c = r.stdout.split("## arm C", 1)[1]
        jobs_b = re.findall(r"^\+\S+ (\S+) \[\w+\]:", b, re.M)
        jobs_c = re.findall(r"^\+\S+ (\S+) \[\w+\] on (\w+):", c, re.M)
        self.assertEqual(len(jobs_b), 14)
        self.assertEqual(jobs_b, [j for j, _ in jobs_c])
        self.assertEqual({n for _, n in jobs_c}, {"desk", "spare"})
        # Both arms are blut: neither is throttled to the wrappers' slots.
        self.assertNotIn("--pool", r.stdout)

    def test_run_sh_reverts_the_slices_it_capped(self):
        with open(os.path.join(BAKEOFF, "run.sh")) as f:
            text = f.read()
        body = text.split("stop_slices() {", 1)[1].split("\n}", 1)[0]
        self.assertIn('--user stop "${all[@]}"', body)
        self.assertIn('--user revert "${all[@]}"', body)
        self.assertIn("stop_slices", text.split("cleanup() {", 1)[1].split("\n}", 1)[0])


if __name__ == "__main__":
    unittest.main()
