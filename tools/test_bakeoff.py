# SPDX-License-Identifier: AGPL-3.0-or-later
"""The H2 bake-off (docs/BAKEOFF.md): verdict.py judges fixtures the right
way and fails closed; the committed criteria, jobs and schedules parse; and
run.sh --dry-run gives both arms the same submissions without touching the
host.

stdlib unittest (CI's release-gates job runs it from tools/).
"""

import contextlib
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
        v = None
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
        self.assertEqual(names, ["schedule-ci4.toml", "schedule-ci4s.toml", "schedule-smoke.toml", "schedule-trace13.toml"])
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


if __name__ == "__main__":
    unittest.main()
