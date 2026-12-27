# SPDX-License-Identifier: AGPL-3.0-or-later
"""load.py turns a trace into blut run DAG files, or into the same jobs through
today's wrappers, deterministically, and refuses bad input and scratch on
/mnt/4tb.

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
SCRIPTS = os.path.join(HERE, "..", "scripts", "responsiveness")
TRACE = os.path.join(SCRIPTS, "trace-ci13.jsonl")
EXAMPLE = os.path.join(SCRIPTS, "projects.example.toml")

_SPEC = importlib.util.spec_from_file_location("load", os.path.join(SCRIPTS, "load.py"))
load = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(load)


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = load.main(argv)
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
class Emit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.scratch = os.path.join(self.tmp.name, "scratch")

    def emit(self, *extra, trace=TRACE, out="out"):
        out_dir = os.path.join(self.tmp.name, out)
        code, stdout, err = run(["emit", "--trace", trace, "--out", out_dir, "--scratch", self.scratch, *extra])
        return code, out_dir, err

    def launch(self, out_dir):
        with open(os.path.join(out_dir, "launch.jsonl"), encoding="utf-8") as f:
            return {rec["job"]: rec for rec in map(json.loads, f)}

    def toml(self, out_dir, job):
        with open(os.path.join(out_dir, "jobs", f"blut-resp-{job}.toml"), "rb") as f:
            return tomllib.load(f)

    def test_the_trace_has_thirteen_projects_and_a_trial(self):
        code, out_dir, err = self.emit()
        self.assertEqual(code, 0, err)
        launch = self.launch(out_dir)
        self.assertEqual(len([j for j in launch.values() if j["class"] == "ci"]), 13)
        self.assertEqual(len({j["project"] for j in launch.values() if j["class"] == "ci"}), 13)
        self.assertEqual([j["job"] for j in launch.values() if j["trial"]], ["trial"])

    def test_a_job_becomes_a_dag_with_needs_durations_and_timeouts(self):
        code, out_dir, err = self.emit()
        self.assertEqual(code, 0, err)
        dag = self.toml(out_dir, "p01")
        self.assertEqual(dag["version"], 1)
        nodes = {n["id"]: n for n in dag["node"]}
        self.assertEqual(list(nodes), ["compile", "link", "test"])
        self.assertNotIn("after", nodes["compile"])
        self.assertEqual(nodes["link"]["after"], ["compile"])
        self.assertEqual(nodes["test"]["after"], ["link"])
        self.assertEqual(nodes["compile"]["needs"], "cpu=12,ram=6G")
        self.assertEqual(nodes["link"]["needs"], "cpu=1,ram=10G")
        # The run lasts the node's duration; the timeout is 1.5 times it plus 60 s
        # (blut's hard limit is 30 s after that).
        argv = nodes["compile"]["run"]
        self.assertEqual(argv[0], "stress-ng")
        self.assertEqual(argv[argv.index("--timeout") + 1], "300s")
        self.assertEqual(argv[argv.index("--cpu") + 1], "12")
        self.assertEqual(nodes["compile"]["timeout"], "510s")
        self.assertEqual(nodes["link"]["timeout"], "128s")
        test = nodes["test"]["run"]
        self.assertIn("--iomix", test)
        self.assertEqual(test[test.index("--temp-path") + 1], os.path.join(self.scratch, "p01"))
        rec = self.launch(out_dir)["p01"]
        self.assertEqual(rec["class"], "ci")
        self.assertEqual(
            rec["argv"],
            ["blut", "run", "--class", "ci", "--project", "p01", "--wait", "2h", "jobs/blut-resp-p01.toml"],
        )

    def test_trial_like_nodes_are_batch_with_hard_timeouts_and_never_freezable(self):
        code, out_dir, err = self.emit()
        self.assertEqual(code, 0, err)
        rec = self.launch(out_dir)["trial"]
        self.assertEqual(rec["class"], "batch")
        self.assertFalse(rec["freezable"])
        self.assertNotIn("--freezable", rec["argv"])
        self.assertEqual(rec["argv"][rec["argv"].index("--class") + 1], "batch")
        dag = self.toml(out_dir, "trial")
        trials = [n for n in dag["node"] if n["id"].startswith("trial-")]
        self.assertEqual(len(trials), 4)
        for n in trials:
            self.assertEqual(n["timeout"], "1200s")
            self.assertIn("--cpu-load", n["run"])
        # The command_gpu stub only when a GPU is free.
        self.assertNotIn("gpu-stub", [n["id"] for n in dag["node"]])
        code, out_dir, err = self.emit("--gpu-stub", out="gpu")
        self.assertEqual(code, 0, err)
        stub = [n for n in self.toml(out_dir, "trial")["node"] if n["id"] == "gpu-stub"]
        self.assertEqual(len(stub), 1)
        self.assertEqual(stub[0]["needs"], "cpu=1,gpu=1")
        self.assertEqual(stub[0]["run"], ["sleep", "300"])
        with open(os.path.join(out_dir, "launch.jsonl"), encoding="utf-8") as f:
            for line in f:
                self.assertNotIn("--freezable", json.loads(line)["argv"])

    def test_the_trial_contract_is_enforced_on_input(self):
        def trace_with(**over):
            job = {
                "schema": "blut.resp-trace/v1",
                "job": "t",
                "project": "trials",
                "class": "batch",
                "trial": True,
                "nodes": [{"id": "a", "kind": "trial", "cpu": 2, "duration_s": 60}],
            }
            job.update(over)
            path = os.path.join(self.tmp.name, "t.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps(job) + "\n")
            return path

        code, _, err = self.emit(trace=trace_with(freezable=True))
        self.assertEqual(code, 2)
        self.assertIn("never freezable", err)
        code, _, err = self.emit(trace=trace_with(**{"class": "ci"}))
        self.assertEqual(code, 2)
        self.assertIn("class batch", err)
        code, _, err = self.emit(trace=trace_with(trial=False, freezable=True, **{"class": "ci"}))
        self.assertEqual(code, 2)
        self.assertIn("only batch work may be freezable", err)

    def test_output_is_deterministic_per_seed(self):
        args = ("--arrival", "poisson", "--rate", "6")
        self.assertEqual(self.emit(*args, "--seed", "7", out="a")[0], 0)
        self.assertEqual(self.emit(*args, "--seed", "7", out="b")[0], 0)
        self.assertEqual(self.emit(*args, "--seed", "8", out="c")[0], 0)
        a, b, c = (read_tree(os.path.join(self.tmp.name, d)) for d in "abc")
        self.assertEqual(a, b)
        self.assertNotEqual(a["launch.jsonl"], c["launch.jsonl"])
        arrivals = [json.loads(x)["arrival_s"] for x in a["launch.jsonl"].decode().splitlines()]
        self.assertEqual(arrivals, sorted(arrivals))
        self.assertGreater(arrivals[-1], 0)

    def test_scratch_under_mnt_4tb_is_refused(self):
        code, out, err = run(
            ["emit", "--trace", TRACE, "--out", os.path.join(self.tmp.name, "x"), "--scratch", "/mnt/4tb/tmp/resp"]
        )
        self.assertEqual(code, 2)
        self.assertIn("under /mnt/4tb", err)
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "x")))

    def test_a_symlink_into_a_forbidden_root_is_refused(self):
        forbidden = os.path.join(self.tmp.name, "bigdisk")
        os.makedirs(forbidden)
        link = os.path.join(self.tmp.name, "looks-local")
        os.symlink(forbidden, link)
        code, _, err = run(
            [
                "emit",
                "--trace",
                TRACE,
                "--out",
                os.path.join(self.tmp.name, "x"),
                "--scratch",
                link + "/s",
                "--forbid",
                forbidden,
            ]
        )
        self.assertEqual(code, 2)
        self.assertIn("refused", err)

    def test_a_duration_history_replays_as_chained_jobs(self):
        hist = os.path.join(self.tmp.name, "durations.jsonl")
        needs = {
            "cpu_millis": 4000,
            "ram_bytes": 2 << 30,
            "gpu": {"count": 0, "min_vram_mib": 0},
            "io": None,
            "pools": {},
        }
        rows = [
            {
                "workload": "w",
                "stage": "command",
                "class": "ci",
                "needs": needs,
                "elapsed_ms": 30_000,
                "queued_ms": 0,
                "outcome": "done",
                "finished_unix_ms": 1_000_030_000,
                "job_id": "J1",
                "node_idx": 0,
                "repo": "https://example.org/owner/alpha.git",
            },
            {
                "workload": "w",
                "stage": "command",
                "class": "ci",
                "elapsed_ms": 10_000,
                "outcome": "done",
                "finished_unix_ms": 1_000_040_000,
                "job_id": "J1",
                "node_idx": 1,
            },
            {
                "workload": "w",
                "stage": "command",
                "class": "batch",
                "elapsed_ms": 5_000,
                "outcome": "failed",
                "finished_unix_ms": 1_000_065_000,
                "job_id": "J2",
                "node_idx": 0,
            },
        ]
        with open(hist, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        code, out_dir, err = self.emit(trace=hist)
        self.assertEqual(code, 0, err)
        launch = self.launch(out_dir)
        self.assertEqual(sorted(launch), ["h0001", "h0002"])
        self.assertEqual(launch["h0001"]["project"], "alpha")
        self.assertEqual(launch["h0002"]["class"], "batch")
        self.assertEqual(launch["h0002"]["arrival_s"], 60.0)
        nodes = self.toml(out_dir, "h0001")["node"]
        self.assertEqual(nodes[0]["needs"], "cpu=4,ram=2G")
        self.assertEqual(nodes[1]["after"], ["n0"])
        self.assertEqual(nodes[1]["run"][nodes[1]["run"].index("--timeout") + 1], "10s")

    def test_an_unknown_trace_key_is_named(self):
        path = os.path.join(self.tmp.name, "bad.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "schema": "blut.resp-trace/v1",
                        "job": "a",
                        "project": "a",
                        "class": "ci",
                        "nodes": [],
                        "prioritee": 1,
                    }
                )
                + "\n"
            )
        code, _, err = self.emit(trace=path)
        self.assertEqual(code, 2)
        self.assertIn("prioritee", err)


@unittest.skipIf(tomllib is None, "needs Python 3.11+")
class Manifest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def emit(self, manifest, *extra):
        out_dir = os.path.join(self.tmp.name, "out")
        return run(
            ["emit", "--manifest", manifest, "--out", out_dir, "--scratch", os.path.join(self.tmp.name, "s"), *extra]
        ), out_dir

    def test_the_example_manifest_loads(self):
        (code, _, err), out_dir = self.emit(EXAMPLE)
        self.assertEqual(code, 0, err)
        with open(os.path.join(out_dir, "launch.jsonl"), encoding="utf-8") as f:
            recs = [json.loads(x) for x in f]
        self.assertGreaterEqual(len(recs), 2)
        first = recs[0]
        with open(os.path.join(out_dir, first["file"]), "rb") as f:
            dag = tomllib.load(f)
        self.assertEqual(len(dag["node"]), 1)
        self.assertTrue(os.path.isabs(dag["node"][0]["cwd"]))

    def test_a_bad_manifest_key_is_named(self):
        path = os.path.join(self.tmp.name, "projects.toml")
        with open(path, "w", encoding="utf-8") as f:
            f.write(
                'schema = "blut.resp-projects/v1"\n'
                "[[project]]\n"
                'name = "alpha"\nworktree = "/tmp/alpha"\nrun = ["true"]\n'
                "[[project]]\n"
                'name = "beta"\nworktree = "/tmp/beta"\nrun = ["true"]\nnedds = "cpu=4"\n'
            )
        (code, _, err), _ = self.emit(path)
        self.assertEqual(code, 2)
        self.assertIn("[[project]] #2 (beta): unknown key 'nedds'", err)

    def test_run_and_sh_are_exclusive(self):
        path = os.path.join(self.tmp.name, "projects.toml")
        with open(path, "w", encoding="utf-8") as f:
            f.write(
                'schema = "blut.resp-projects/v1"\n[[project]]\nname = "a"\nworktree = "/tmp/a"\nrun = ["x"]\nsh = "x"\n'
            )
        (code, _, err), _ = self.emit(path)
        self.assertEqual(code, 2)
        self.assertIn("exactly one of 'run' and 'sh'", err)


@unittest.skipIf(tomllib is None, "needs Python 3.11+")
@unittest.skipIf(shutil.which("bash") is None, "needs bash")
def _outside_a_slot():
    """The test's environment without the slot variables of a wrapper it runs under.

    A test run inside ``oneoff`` or ``heavy`` inherits ``HEAVY_POOL`` and the
    other ``HEAVY_*`` settings, which the fake wrappers would echo back.
    """
    return {k: v for k, v in os.environ.items() if not k.startswith("HEAVY_")}


class WrappersArm(unittest.TestCase):
    """The same trace through heavy/oneoff/priority-build, here as logging shims."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.scratch = os.path.join(self.tmp.name, "scratch")
        self.bin = os.path.join(self.tmp.name, "bin")
        os.makedirs(self.bin)
        self.log = os.path.join(self.tmp.name, "calls.log")
        for name in ("heavy", "oneoff", "priority-build"):
            path = os.path.join(self.bin, name)
            with open(path, "w", encoding="utf-8") as f:
                # Log the wrapper, the pool and the command; fail a node when told to.
                f.write(
                    "#!/bin/sh\n"
                    f'echo "{name} ${{HEAVY_POOL:--}} $*" >> "{self.log}"\n'
                    'case "$*" in *"$FAIL_MATCH"*) [ -n "$FAIL_MATCH" ] && exit 1 ;; esac\n'
                    "exit 0\n"
                )
            os.chmod(path, 0o755)

    def emit(self, arm):
        out_dir = os.path.join(self.tmp.name, arm)
        code, _, err = run(["emit", "--trace", TRACE, "--arm", arm, "--out", out_dir, "--scratch", self.scratch])
        self.assertEqual(code, 0, err)
        return out_dir

    def run_script(self, out_dir, job, fail=""):
        env = dict(_outside_a_slot(), BLUT_RESP_WRAPPERS=self.bin, FAIL_MATCH=fail, TMPDIR=self.tmp.name)
        return subprocess.run(
            ["bash", os.path.join(out_dir, "jobs", f"blut-resp-{job}.sh")],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    def calls(self):
        with open(self.log, encoding="utf-8") as f:
            return f.read().splitlines()

    def test_both_arms_run_the_same_commands(self):
        blut_dir, wrap_dir = self.emit("blut"), self.emit("wrappers")
        with open(os.path.join(blut_dir, "launch.jsonl"), encoding="utf-8") as f:
            blut = [json.loads(x) for x in f]
        with open(os.path.join(wrap_dir, "launch.jsonl"), encoding="utf-8") as f:
            wrap = [json.loads(x) for x in f]
        key = lambda r: (r["job"], r["class"], r["arrival_s"], r["nodes"])  # noqa: E731
        self.assertEqual([key(r) for r in blut], [key(r) for r in wrap])
        self.assertEqual(wrap[0]["argv"][0], "bash")
        for rec in blut:
            with open(os.path.join(blut_dir, rec["file"]), "rb") as f:
                dag = tomllib.load(f)
            with open(os.path.join(wrap_dir, f"jobs/blut-resp-{rec['job']}.sh"), encoding="utf-8") as f:
                script = f.read()
            for node in dag["node"]:
                with self.subTest(job=rec["job"], node=node["id"]):
                    timeout = node["timeout"]
                    self.assertIn(f"timeout -k 30 {timeout} {' '.join(node['run'])}", script)

    def test_nodes_start_in_dependency_order_through_the_named_wrapper(self):
        wrap_dir = self.emit("wrappers")
        done = self.run_script(wrap_dir, "p01")
        self.assertEqual(done.returncode, 0, done.stderr)
        calls = self.calls()
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(c.startswith("priority-build - timeout -k 30 ") for c in calls), calls)
        self.assertIn("--timeout 300s", calls[0])
        self.assertIn("--timeout 45s", calls[1])
        self.assertIn("--timeout 180s", calls[2])
        os.remove(self.log)
        done = self.run_script(wrap_dir, "p10")  # heavy:wd, with a lint node beside the chain
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue(all(c.startswith("heavy wd ") for c in self.calls()), self.calls())
        self.assertEqual(len(self.calls()), 4)

    def test_a_failed_node_stops_only_its_dependants(self):
        wrap_dir = self.emit("wrappers")
        done = self.run_script(wrap_dir, "p10", fail="--timeout 50s")  # p10's link
        self.assertEqual(done.returncode, 1)
        calls = self.calls()
        self.assertTrue(any("--timeout 270s" in c for c in calls))  # compile ran
        self.assertTrue(any("--timeout 90s" in c for c in calls))  # lint ran
        self.assertFalse(any("--timeout 160s" in c for c in calls))  # test did not
        self.assertIn("node test: link failed, not started", done.stderr)

    def test_replay_runs_each_job_and_records_its_exit(self):
        wrap_dir = self.emit("wrappers")
        launch = os.path.join(wrap_dir, "launch.jsonl")
        with open(launch, encoding="utf-8") as f:
            recs = [json.loads(x) for x in f if json.loads(x)["job"] in ("p09", "p12")]
        with open(launch, "w", encoding="utf-8") as f:
            for rec in recs:
                rec["arrival_s"] = 0
                f.write(json.dumps(rec) + "\n")
        env = dict(_outside_a_slot(), BLUT_RESP_WRAPPERS=self.bin, FAIL_MATCH="--timeout 200s", TMPDIR=self.tmp.name)
        done = subprocess.run(
            [sys.executable, os.path.join(SCRIPTS, "load.py"), "replay", "--dir", wrap_dir],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(done.returncode, 1, done.stderr)  # p12's only node failed
        with open(os.path.join(wrap_dir, "results.jsonl"), encoding="utf-8") as f:
            results = {r["job"]: r for r in map(json.loads, f)}
        self.assertEqual(results["p09"]["exit"], 0)
        self.assertEqual(results["p12"]["exit"], 1)
        self.assertTrue(os.path.isdir(os.path.join(self.scratch, "p09")))
        code, out, _ = run(["replay", "--dir", wrap_dir, "--dry-run"])
        self.assertEqual(code, 0)
        self.assertIn("+0s p09 (ci): bash jobs/blut-resp-p09.sh", out)


def hermetic_run_env(tmp):
    """systemd-run, systemctl, loginctl and blut replaced by a shim that logs and fails."""
    shim = os.path.join(tmp, "refuse")
    log = os.path.join(tmp, "host-calls.log")
    with open(shim, "w", encoding="utf-8") as f:
        f.write(f'#!/bin/sh\necho "$0 $*" >> "{log}"\nexit 97\n')
    os.chmod(shim, 0o755)
    env = dict(os.environ, BLUT_RESP_SHIM_LOG=log)
    for var in ("BLUT_RESP_SYSTEMD_RUN", "BLUT_RESP_SYSTEMCTL", "BLUT_RESP_LOGINCTL", "BLUT_RESP_BLUT"):
        env[var] = shim
    return env


class RunShDryRun(unittest.TestCase):
    """run.sh with every host program replaced, so a broken --dry-run starts nothing."""

    def test_the_plan_names_every_phase_and_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = hermetic_run_env(tmp)
            done = subprocess.run(
                [
                    "bash",
                    os.path.join(SCRIPTS, "run.sh"),
                    "--dry-run",
                    "--out",
                    os.path.join(tmp, "o"),
                    "--id",
                    "t1",
                    "--scratch",
                    os.path.join(tmp, "s"),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertFalse(os.path.exists(env["BLUT_RESP_SHIM_LOG"]), "--dry-run ran a host program")
        self.assertEqual(done.returncode, 0, done.stderr)
        out = done.stdout
        shim = env["BLUT_RESP_SYSTEMD_RUN"]
        for needle in (
            "--user --quiet --collect --unit=app-blut-resp-probe-t1.service --slice=app.slice",
            "--unit=blut-resp-sample-t1.service",
            "load.py emit --trace",
            "--arm wrappers",
            "--arm blut",
            f"{shim} host presence set away",
            f"{shim} host presence set present",
            f"{shim} host presence clear",
            f"{shim} --user stop blut-resp-sample-t1.service app-blut-resp-probe-t1.service blut-resp-t1.slice",
        ):
            self.assertIn(needle, out)
        self.assertNotIn("pkill", out)
        self.assertNotIn("set-property", out)

    def test_it_needs_yes_and_a_known_phase(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = hermetic_run_env(tmp)
            done = subprocess.run(
                ["bash", os.path.join(SCRIPTS, "run.sh"), "--phases", "A,Z", "--out", os.path.join(tmp, "o")],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertFalse(os.path.exists(env["BLUT_RESP_SHIM_LOG"]))
        self.assertEqual(done.returncode, 2)
        self.assertIn("unknown phase 'Z'", done.stderr)


class NowMs(unittest.TestCase):
    """run.sh's phase times are the wall clock in ms, whatever `date` prints."""

    def test_now_ms_is_the_wall_clock_without_date(self):
        # uutils date (Ubuntu 26.04) prints %3N without its leading zeros, so
        # x.024 s read as x.240 and a phase could end before it began. A `date`
        # that lies proves run.sh no longer asks it.
        with open(os.path.join(SCRIPTS, "run.sh"), encoding="utf-8") as f:
            defs = [line for line in f if line.startswith("now_ms()")]
        self.assertEqual(len(defs), 1, defs)
        with tempfile.TemporaryDirectory() as tmp:
            bindir = os.path.join(tmp, "bin")
            os.makedirs(bindir)
            date = os.path.join(bindir, "date")
            with open(date, "w", encoding="utf-8") as f:
                f.write("#!/bin/sh\necho 1\n")
            os.chmod(date, 0o755)
            env = dict(os.environ, PATH=f"{bindir}:{os.environ.get('PATH', '/usr/bin:/bin')}")
            script = defs[0] + "for _ in $(seq 20); do now_ms; done\n"
            before = int(time.time() * 1000)
            done = subprocess.run(
                ["bash", "-c", script], env=env, capture_output=True, text=True, timeout=30, check=True
            )
            after = int(time.time() * 1000)
        stamps = [int(x) for x in done.stdout.split()]
        self.assertEqual(len(stamps), 20, done.stdout)
        self.assertEqual(stamps, sorted(stamps))
        for ms in stamps:
            self.assertTrue(before <= ms <= after, (before, ms, after))

    def test_no_script_asks_date_for_sub_second_digits(self):
        # Every %N use in a shell script is the same uutils bug waiting to happen.
        root = os.path.join(HERE, "..")
        offenders = []
        for top in ("scripts", "tools", ".github"):
            for dirpath, _, files in os.walk(os.path.join(root, top)):
                for name in files:
                    if not name.endswith((".sh", ".yml", ".yaml")):
                        continue
                    path = os.path.join(dirpath, name)
                    with open(path, encoding="utf-8", errors="replace") as f:
                        for n, line in enumerate(f, 1):
                            code = line.split("#", 1)[0]
                            if "date" in code and re.search(r"%[0-9]*N", code):
                                offenders.append(f"{os.path.relpath(path, root)}:{n}: {line.strip()}")
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
