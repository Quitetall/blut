# SPDX-License-Identifier: AGPL-3.0-or-later
"""The responsiveness report passes a good run, fails each planted violation,
and never passes on missing, truncated or foreign input.

stdlib unittest (CI's release-gates job runs it from tools/). The good run is
tools/fixtures/responsiveness/good-run, written by gen_good_run.py beside it;
each test plants one violation in a copy.
"""

import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..", "scripts", "responsiveness")
FIXTURES = os.path.join(HERE, "fixtures", "responsiveness")
GOOD = os.path.join(FIXTURES, "good-run")
sys.path.insert(0, os.path.abspath(SCRIPTS))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


report = load("report", os.path.join(SCRIPTS, "report.py"))
sample = load("sample", os.path.join(SCRIPTS, "sample.py"))
probe = load("probe", os.path.join(SCRIPTS, "probe.py"))
gen = load("gen_good_run", os.path.join(FIXTURES, "gen_good_run.py"))

T0 = gen.T0


def run_report(run_dir, *extra):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = report.main(["--run", run_dir, *extra])
    return code, out.getvalue(), err.getvalue()


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, separators=(",", ":"), sort_keys=True) + "\n")


def hermetic_run_env(tmp, **extra):
    """An environment in which run.sh can start nothing on this machine.

    systemd-run, systemctl, loginctl and blut are replaced by one shim that
    records its argv in ``BLUT_RESP_SHIM_LOG`` and fails, so a test that
    reaches them by mistake fails instead of starting units on the host.
    """
    shim = os.path.join(tmp, "refuse")
    log = os.path.join(tmp, "host-calls.log")
    with open(shim, "w", encoding="utf-8") as f:
        f.write(f'#!/bin/sh\necho "$0 $*" >> "{log}"\nexit 97\n')
    os.chmod(shim, 0o755)
    env = dict(os.environ, BLUT_RESP_SHIM_LOG=log)
    for var in ("BLUT_RESP_SYSTEMD_RUN", "BLUT_RESP_SYSTEMCTL", "BLUT_RESP_LOGINCTL", "BLUT_RESP_BLUT"):
        env[var] = shim
    env.update(extra)
    return env


def in_phase(t_ms, start_s, end_s):
    return T0 + start_s * 1000 <= t_ms <= T0 + end_s * 1000


class PsiParsing(unittest.TestCase):
    def read(self, name):
        with open(os.path.join(FIXTURES, "psi", name), encoding="utf-8") as f:
            return f.read()

    def test_system_files_have_some_and_full(self):
        cpu = sample.parse_pressure(self.read("system-cpu"))
        self.assertEqual(cpu["some"]["total"], 34954018315)
        self.assertEqual(cpu["some"]["avg10"], 8.61)
        self.assertEqual(cpu["full"]["total"], 0)
        io_ = sample.parse_pressure(self.read("system-io"))
        self.assertEqual(io_["full"]["avg10"], 73.32)

    def test_the_irq_file_has_only_a_full_line(self):
        irq = sample.parse_pressure(self.read("system-irq"))
        self.assertEqual(set(irq), {"full"})
        self.assertEqual(irq["full"]["total"], 1637197398)

    def test_cgroup_files(self):
        for name, total in (
            ("cgroup-cpu.pressure", 964402590),
            ("cgroup-memory.pressure", 66677215),
            ("cgroup-io.pressure", 5123456789),
        ):
            with self.subTest(name=name):
                self.assertEqual(sample.parse_pressure(self.read(name))["some"]["total"], total)

    def test_a_truncated_file_is_an_error(self):
        with self.assertRaises(sample.InputError):
            sample.parse_pressure(self.read("truncated.pressure"))
        with self.assertRaises(sample.InputError):
            sample.parse_pressure("")

    def test_slice_paths_nest_on_dashes(self):
        self.assertEqual(sample.slice_path("ci.slice"), "ci.slice")
        self.assertEqual(sample.slice_path("blut-resp-x.slice"), "blut.slice/blut-resp.slice/blut-resp-x.slice")

    def test_proc_stat_counts_iowait_as_idle(self):
        got = sample.parse_proc_stat("cpu  100 10 50 700 100 5 5 0 0 0\ncpu0 1 1 1 1 1 1 1 1 1 1\n")
        self.assertEqual(got, {"busy": 170, "total": 970})


class Shares(unittest.TestCase):
    def phase(self, totals):
        samples = [
            {
                "schema": sample.SCHEMA,
                "t_unix_ms": T0 + i * 1000,
                "cgroups": {"session.slice": {"psi": {"cpu": {"some": {"total": t}}}}},
            }
            for i, t in enumerate(totals)
        ]
        rec = {"phase": "C", "kind": "present", "start_unix_ms": T0, "end_unix_ms": T0 + 10_000}
        slo = {"coverage": {"min_fraction": 0.9}}
        return report.Phase(rec, [], samples, slo)

    def test_the_share_is_the_total_delta_over_the_window(self):
        # 500 000 us of stall over 10 s is exactly 5%, whatever avg10 said.
        ph = self.phase([1_000_000] + [1_200_000] * 9 + [1_500_000])
        self.assertAlmostEqual(ph.stall_share("session.slice", "cpu", "some", "P2"), 0.05)

    def test_an_absent_cgroup_is_missing_input(self):
        ph = self.phase([1, 2])
        with self.assertRaises(report.InputError):
            ph.stall_share("probe", "cpu", "some", "P3")


class Percentiles(unittest.TestCase):
    def test_histogram_percentiles_round_up_to_a_bucket_edge(self):
        values = [100.0] * 990 + [10_000.0] * 10
        t = probe.summarize_ticks(values, values, 0)
        self.assertEqual(t["n"], 1000)
        self.assertEqual(t["max_us"], 10_000.0)
        self.assertGreaterEqual(t["p50_us"], 100.0)
        self.assertLess(t["p50_us"], 110.0)  # one bucket is about 9% wide
        self.assertGreaterEqual(t["p99_us"], 100.0)
        self.assertLess(t["p99_us"], 110.0)  # rank 990 is still 100 us
        self.assertEqual(t["p999_us"], 10_000.0)  # capped at the exact maximum
        self.assertEqual(t["over_7ms"], 10)
        self.assertEqual(t["over_17ms"], 0)

    def test_merged_histograms_give_the_phase_percentile(self):
        quiet = probe.summarize_ticks([100.0] * 250, [], 0)
        late = probe.summarize_ticks([8000.0] * 250, [], 0)
        merged = {}
        for t in (quiet, quiet, quiet, late):
            for b, n in t["hist"].items():
                merged[b] = merged.get(b, 0) + n
        self.assertLess(probe.hist_percentile(merged, 0.5, 8000.0), 110.0)
        self.assertGreaterEqual(probe.hist_percentile(merged, 0.99, 8000.0), 8000.0)

    def test_nearest_rank(self):
        self.assertEqual(report.pct([1, 2, 3, 4], 0.5), 2)
        self.assertEqual(report.pct(list(range(1, 101)), 0.95), 95)


class Report(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run_dir = os.path.join(self.tmp.name, "run")
        shutil.copytree(GOOD, self.run_dir)

    def path(self, name):
        return os.path.join(self.run_dir, name)

    def edit(self, name, fn):
        records = read_jsonl(self.path(name))
        write_jsonl(self.path(name), [fn(r) or r for r in records])

    def failed_checks(self, out_dir=None):
        with open(os.path.join(out_dir or self.run_dir, "summary.json"), encoding="utf-8") as f:
            summary = json.load(f)
        return summary, {(ph["phase"], c["id"]) for ph in summary["phases"] for c in ph["checks"] if not c["pass"]}

    # -- the good run

    def test_the_good_fixture_passes(self):
        code, out, err = run_report(self.run_dir)
        self.assertEqual(code, 0, err)
        summary, failed = self.failed_checks()
        self.assertEqual(summary["schema"], "blut.responsiveness/v1")
        self.assertEqual(summary["verdict"], "pass")
        self.assertEqual(summary["gated"], ["A", "C", "D", "E", "O"])
        # B is the not-gated comparison arm: its P1 failure shows, and does not fail the run.
        self.assertEqual(failed, {("B", "P1")})
        ids = {(ph["phase"], c["id"]) for ph in summary["phases"] for c in ph["checks"]}
        for want in ("P1", "P2", "P3", "P4", "P5", "P6", "P7"):
            self.assertIn(("C", want), ids)
        for want in ("U1", "U2", "U3", "U4"):
            self.assertIn(("D", want), ids)
        self.assertIn(("E", "R1"), ids)
        self.assertIn(("O", "O1"), ids)
        self.assertIn("| C | present | P1 |", out)
        self.assertTrue(os.path.exists(self.path("summary.md")))
        self.assertEqual(len(summary["inputs"]["probe.jsonl"]["sha256"]), 64)

    def test_the_fixture_is_what_the_generator_writes(self):
        fresh = os.path.join(self.tmp.name, "fresh")
        gen.write(fresh)
        for name in sorted(os.listdir(fresh)):
            with self.subTest(name=name):
                with open(os.path.join(fresh, name), "rb") as a, open(os.path.join(GOOD, name), "rb") as b:
                    self.assertEqual(a.read(), b.read(), f"{name}: rerun gen_good_run.py")

    def test_gating_only_the_named_phases(self):
        def b_is_good(rec):
            if in_phase(rec["t_unix_ms"], 12, 22):
                rec["tick"] = probe.summarize_ticks([400.0] * 250, [], 0)

        code, _, _ = run_report(self.run_dir, "--phases", "B")
        self.assertEqual(code, 1)
        self.edit("probe.jsonl", b_is_good)
        code, _, err = run_report(self.run_dir, "--phases", "C,D,E")
        self.assertEqual(code, 0, err)

    # -- planted violations: each exits 1

    def assert_fails(self, phase, check):
        code, _, err = run_report(self.run_dir)
        self.assertEqual(code, 1, err)
        summary, failed = self.failed_checks()
        self.assertEqual(summary["verdict"], "fail")
        self.assertIn((phase, check), failed)
        self.assertIn(phase, summary["failed"])

    def test_p1_tick_p99(self):
        def late(rec):
            if in_phase(rec["t_unix_ms"], 22, 34):
                rec["tick"] = probe.summarize_ticks([400.0] * 240 + [9000.0] * 10, [], 0)

        self.edit("probe.jsonl", late)
        self.assert_fails("C", "P1")

    def test_p2_session_pressure(self):
        def stalled(rec):
            k = (rec["t_unix_ms"] - T0) // 1000
            if 22 <= k <= 34:
                rec["cgroups"]["session.slice"]["psi"]["cpu"]["some"]["total"] += (k - 22) * 50_000

        self.edit("samples.jsonl", stalled)
        self.assert_fails("C", "P2")

    def test_p3_app_slice_io_stalls_the_probe(self):
        def io_stall(rec):
            k = (rec["t_unix_ms"] - T0) // 1000
            if 22 <= k <= 34:
                rec["cgroups"]["probe"]["psi"]["io"]["some"]["total"] += (k - 22) * 200_000

        self.edit("samples.jsonl", io_stall)
        self.assert_fails("C", "P3")

    def test_p5_refault(self):
        def refault(rec):
            if in_phase(rec["t_unix_ms"], 22, 34):
                for ev in rec["mem"]:
                    ev["majflt"] = 512

        self.edit("probe.jsonl", refault)
        self.assert_fails("C", "P5")

    def test_u1_away_utilisation(self):
        def idle_away(rec):
            k = (rec["t_unix_ms"] - T0) // 1000
            if k > 34:
                # From second 34 on, the machine is half idle.
                extra = (min(k, 49) - 34) * int(3200 * 0.45)
                rec["stat"]["busy"] -= extra

        self.edit("samples.jsonl", idle_away)
        self.assert_fails("D", "U1")

    def test_u2_idle_while_work_waits(self):
        def idle_seconds(rec):
            # The first two seconds of D drop from 85% to 50% busy while two
            # nodes wait on capacity alone; the average after the settle time
            # (U1) and the ramp (U3) are unchanged.
            k = (rec["t_unix_ms"] - T0) // 1000
            if k == 35:
                rec["stat"]["busy"] -= 1120
            elif k >= 36:
                rec["stat"]["busy"] -= 2240

        self.edit("samples.jsonl", idle_seconds)
        self.assert_fails("D", "U2")
        _, failed = self.failed_checks()
        self.assertEqual(failed - {("B", "P1")}, {("D", "U2")})

    def test_r1_recovery(self):
        def janky_return(rec):
            if in_phase(rec["t_unix_ms"], 52, 58):
                rec["tick"] = probe.summarize_ticks([3000.0] * 249 + [50_000.0], [], 0)

        self.edit("probe.jsonl", janky_return)
        self.assert_fails("E", "R1")

    def test_o1_overhead(self):
        def busy_drivers(rec):
            k = (rec["t_unix_ms"] - T0) // 1000
            rec["cgroups"]["drivers"]["cpu_usage_usec"] += k * 50_000

        self.edit("samples.jsonl", busy_drivers)
        self.assert_fails("O", "O1")

    def test_o1_counts_gpu_probe_runs(self):
        def every_second(rec):
            rec["readings_at_ms"]["gpu_largest_proc_mib"] = rec["t_unix_ms"]

        self.edit("samples.jsonl", every_second)
        self.assert_fails("O", "O1")

    # -- input: exit 2, never a pass

    def assert_incomplete(self, needle=""):
        code, _, err = run_report(self.run_dir)
        self.assertEqual(code, 2, err)
        self.assertIn(needle, err)
        self.assertFalse(os.path.exists(self.path("summary.json")))

    def test_a_missing_file(self):
        os.remove(self.path("samples.jsonl"))
        self.assert_incomplete("samples.jsonl: missing")

    def test_a_truncated_last_line(self):
        with open(self.path("probe.jsonl"), "rb") as f:
            data = f.read()
        with open(self.path("probe.jsonl"), "wb") as f:
            f.write(data[: len(data) - 40])
        self.assert_incomplete("truncated")

    def test_a_last_line_without_its_newline(self):
        # Cut between two JSON lines' worth of digits: still JSON, still truncated.
        with open(self.path("samples.jsonl"), "rb") as f:
            data = f.read()
        with open(self.path("samples.jsonl"), "wb") as f:
            f.write(data.rstrip(b"\n"))
        self.assert_incomplete("the last line has no newline")

    def test_a_phase_whose_samples_stop_early(self):
        records = read_jsonl(self.path("probe.jsonl"))
        write_jsonl(self.path("probe.jsonl"), [r for r in records if r["t_unix_ms"] <= T0 + 28_000])
        self.assert_incomplete("truncated")

    def test_an_absent_probe_cgroup(self):
        def no_probe(rec):
            rec["cgroups"]["probe"] = {"absent": True}

        self.edit("samples.jsonl", no_probe)
        self.assert_incomplete("cgroup probe absent")

    def test_an_aborted_gated_phase(self):
        def abort(rec):
            if rec["phase"] == "D":
                rec["aborted"] = "the session unlocked"

        self.edit("phases.jsonl", abort)
        self.assert_incomplete("phase D was aborted")

    def test_a_run_that_stopped_before_a_planned_phase(self):
        with open(self.path("meta.json"), "w", encoding="utf-8") as f:
            json.dump({"schema": "blut.resp-meta/v1", "id": "fixture", "phases": "A B C D E O"}, f)
        code, _, err = run_report(self.run_dir)
        self.assertEqual(code, 0, err)

        def drop_e(rec):
            return None if rec["phase"] == "E" else rec

        records = [r for r in read_jsonl(self.path("phases.jsonl")) if drop_e(r)]
        write_jsonl(self.path("phases.jsonl"), records)
        os.remove(self.path("summary.json"))
        self.assert_incomplete("planned phase(s) ['E'] were never recorded")

    # -- the host was not quiet: exit 3

    def test_an_idle_baseline_over_the_slo(self):
        def noisy_idle(rec):
            if in_phase(rec["t_unix_ms"], 0, 12):
                rec["tick"] = probe.summarize_ticks([5000.0] * 250, [], 0)

        self.edit("probe.jsonl", noisy_idle)
        code, _, err = run_report(self.run_dir)
        self.assertEqual(code, 3, err)
        summary, failed = self.failed_checks()
        self.assertEqual(summary["verdict"], "not_quiet")
        self.assertIn(("A", "P1"), failed)

    # -- schemas

    def test_an_unknown_probe_schema_is_refused(self):
        def future(rec):
            if rec["seq"] == 5:
                rec["schema"] = "blut.resp-probe/v9"

        self.edit("probe.jsonl", future)
        self.assert_incomplete("unknown schema 'blut.resp-probe/v9'")

    def test_an_unknown_slo_schema_or_key_is_refused(self):
        with open(self.path("slo.toml"), encoding="utf-8") as f:
            text = f.read()
        with open(self.path("slo.toml"), "w", encoding="utf-8") as f:
            f.write(text.replace('schema = "blut.resp-slo/v1"', 'schema = "blut.resp-slo/v2"'))
        self.assert_incomplete("unknown schema 'blut.resp-slo/v2'")
        with open(self.path("slo.toml"), "w", encoding="utf-8") as f:
            f.write(text.replace("p6_io_p99_ms", "p6_io_p99_msec"))
        self.assert_incomplete("unknown key 'p6_io_p99_msec' in [present]")

    def test_an_unknown_phase_kind_is_refused(self):
        def odd(rec):
            if rec["phase"] == "O":
                rec["kind"] = "sideways"

        self.edit("phases.jsonl", odd)
        self.assert_incomplete("unknown kind 'sideways'")

    def test_the_shipped_slo_file_loads(self):
        slo = report.load_slo(os.path.join(SCRIPTS, "slo.toml"))
        self.assertEqual(slo["present"]["p1_tick_p99_ms"], 4.0)
        self.assertEqual(slo["away"]["u1_settle_s"], 60)


class ProbeCheck(unittest.TestCase):
    def test_a_line_missing_a_field_fails_the_check(self):
        with open(os.path.join(GOOD, "probe.jsonl"), encoding="utf-8") as f:
            lines = f.read().splitlines()[:3]
        self.assertEqual(probe.check_lines(lines, 3), [])
        broken = json.loads(lines[1])
        del broken["io"]
        del broken["tick"]["p99_us"]
        problems = probe.check_lines([lines[0], json.dumps(broken), lines[2]], 3)
        self.assertTrue(any("missing ['io']" in p for p in problems), problems)
        self.assertTrue(any("tick missing ['p99_us']" in p for p in problems), problems)
        self.assertTrue(probe.check_lines(lines[:1], 3))  # fewer than one line a second


class Preflight(unittest.TestCase):
    """The preflight refuses a loaded host, as measured on 2026-12-10 00:35."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = self.tmp.name
        self.proc = os.path.join(root, "proc")
        self.cg = os.path.join(root, "cg")
        os.makedirs(self.proc)
        for sl in ("ci.slice", "app.slice", "app.slice/app-firefox@1.service", "app.slice/batch-job.service"):
            os.makedirs(os.path.join(self.cg, "user", sl))
            with open(os.path.join(self.cg, "user", sl, "cpu.stat"), "w", encoding="utf-8") as f:
                f.write("usage_usec 1000\n")
        with open(os.path.join(self.proc, "stat"), "w", encoding="utf-8") as f:
            f.write("cpu  1 1 1 1 1 1 1 1 0 0\n" + "".join(f"cpu{i} 1 1 1 1 1 1 1 1 0 0\n" for i in range(32)))

    def write(self, load, swap_free_kb):
        with open(os.path.join(self.proc, "loadavg"), "w", encoding="utf-8") as f:
            f.write(f"{load} 766.0 300.0 7/9436 1988238\n")
        with open(os.path.join(self.proc, "meminfo"), "w", encoding="utf-8") as f:
            f.write(
                f"MemTotal: 64000000 kB\nMemAvailable: 12600000 kB\nSwapTotal: 65592316 kB\nSwapFree: {swap_free_kb} kB\n"
            )

    def preflight(self):
        out, err = io.StringIO(), io.StringIO()
        argv = [
            "--preflight",
            "--window",
            "0",
            "--proc-root",
            self.proc,
            "--cgroup-root",
            self.cg,
            "--user-cgroup",
            "user",
        ]
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = sample.main(argv)
        return code, json.loads(out.getvalue()), err.getvalue()

    def test_the_loaded_host_of_2026_12_10_is_refused(self):
        self.write(1274.0, 672)
        code, facts, err = self.preflight()
        self.assertEqual(code, 3)
        self.assertIn("load1 1274.0 is above 2.0", err)
        self.assertIn("SwapFree 672 kB", err)
        self.assertEqual(len(facts["refusals"]), 2)

    def test_a_quiet_host_passes(self):
        self.write(0.4, 60_000_000)
        code, facts, _ = self.preflight()
        self.assertEqual(code, 0, facts)
        self.assertEqual(facts["cpus"], 32)

    def test_run_sh_refuses_with_exit_3(self):
        self.write(1274.0, 672)
        shim = os.path.join(self.tmp.name, "py")
        with open(shim, "w", encoding="utf-8") as f:
            f.write(
                "#!/bin/sh\n"
                f'exec "{sys.executable}" "$@" --window 0 --proc-root "{self.proc}" '
                f'--cgroup-root "{self.cg}" --user-cgroup user\n'
            )
        os.chmod(shim, 0o755)
        env = hermetic_run_env(self.tmp.name, BLUT_RESP_PYTHON=shim)
        # No --yes: should the preflight ever wrongly pass, run.sh stops at the
        # consent check (exit 2) instead of starting units on this machine.
        done = subprocess.run(
            ["bash", os.path.join(SCRIPTS, "run.sh"), "--out", os.path.join(self.tmp.name, "out")],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(done.returncode, 3, done.stderr)
        self.assertIn("not quiet", done.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "out")))
        self.assertFalse(os.path.exists(env["BLUT_RESP_SHIM_LOG"]), "run.sh ran a host program")


if __name__ == "__main__":
    unittest.main()
