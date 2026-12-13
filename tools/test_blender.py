# SPDX-License-Identifier: AGPL-3.0-or-later
"""The blender (scripts/blender, docs/BLENDER.md, S7-blender).

Two layers:

- Planted defects, no binary needed: every scenario's check function passes
  a good observation and fails each planted defect, and every check a
  scenario reports is failed by at least one plant, so no check is silent.
- The CI-safe subset end to end (corrupted inputs, readings fixtures, kill -9,
  100-submitter ledger contention, storms, a simulated reboot, clock jumps)
  against a blut binary: $BLUT_BIN, else target/debug/examples/blut_cli
  (`cargo build --example blut_cli`). Without one these
  tests skip and say so; CI's build job runs them after `cargo build`.

stdlib unittest (CI's release-gates job runs it from tools/).
"""

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
BLENDER = HERE.parent / "scripts" / "blender"
sys.path.insert(0, str(BLENDER))

import blender  # noqa: E402
import scenarios  # noqa: E402

GOOD_LEDGER = {
    "tickets": [],
    "leases": [],
    "events": [],
    "bad_event_lines": [],
    "tmp_files": [],
    "lock_free": True,
}

LEDGER_PLANTS = [
    (lambda o: o["ledger"].update(lock_free=False), "ledger.lock is free at the end"),
    (lambda o: o["ledger"].update(bad_event_lines=['{"event":"adm']), "events.jsonl parses line by line"),
    (lambda o: o["ledger"].update(tmp_files=[".x.json.1.tmp"]), "no temp entry files are left"),
    (lambda o: o["ledger"].update(leases=["job-1"]), "no ticket or lease is left"),
]


def sub(name, **kw):
    out = {"name": name, "exit": 0, "job": f"job-{name}", "runs": 1, "outcome": "admitted"}
    out.update(kw)
    return out


def storm(name, **kw):
    out = {"name": name, "exit": 0, "job": f"job-{name}", "state": "done", "started": True,
           "cancelled_at": None, "finished_normally": True, "gen": None}
    out.update(kw)
    return out


GOOD = {
    "kill9": {
        "poll_bound_s": 6.0, "waiter_ticket_reaped": True, "lease_freed": True, "next_admit_s": 2.0,
        "after_storm_admitted": True, "live_after": [], "running_without_driver": [], "units_left": [],
        "units_seen": ["blut-cmd-blender-a-1-1.service"], "ledger": GOOD_LEDGER,
    },
    "contention": {
        "submitters": [sub("s0"), sub("s1", outcome="refused", exit=75), sub("s2", outcome="superseded", exit=130),
                        sub("s3", outcome="superseded_refused", exit=1)],
        "lock_wait_p99_ms": 3.0, "lock_wait_max_ms": 40.0, "order_violations": [],
        "ledger": dict(GOOD_LEDGER, events=[{"event": "admit", "job_id": "job-s0", "at_ms": 1}]),
    },
    "storms": {
        "submitters": [storm("t0"), storm("t1", state="cancelled", started=False, cancelled_at=1.0,
                                          finished_normally=False)],
        "cancel_errors": 0, "cancel_error_sample": "", "newest_superseded": [],
        "ledger": dict(GOOD_LEDGER, events=[{"event": "admit", "job_id": "job-t0", "at_ms": 1}]),
    },
    "limits": {
        "hog_exit": 1, "oom_in_unit": True, "oom_detail": "", "sibling_ok": True, "sibling_exit": 0,
        "probe_ok": True, "probe_detail": "", "ledger": GOOD_LEDGER,
    },
    "disk-full": {
        "full_exit": 1, "full_clear": True, "full_msg": "No space left on device: admission/x",
        "partial": [], "jobs_full_clear": True, "jobs_full_msg": "No space left", "recovered_exit": 0,
        "tmp_left": [], "lock_free": True,
    },
    "corrupt": {
        "events_garbage_exit": 0, "events_appended_clean": True, "unknown_kind_status_ok": True,
        "entry_garbage_exit": 0, "unknown_key_exit": 2, "unknown_key_names_file": True,
        "unknown_key_msg": "broker.toml: unknown key", "missing_admit": True, "error_holds": True,
        "error_msg": "held by blender_error_holds", "error_admit": True, "stateless_live": [],
    },
    "readings": {
        "poll_bound_s": 2.0, "gpu_held": True, "gpu_msg": "held by blender_gpu_trainer", "gpu_lift_s": 0.4,
        "pressure_batch_held": True, "pressure_interactive_ok": True, "per_core_missing_holds": True,
        "per_core_msg": "", "eval_agrees": True,
    },
    "pause": {
        "pause_exit": 0, "pause_msg": "", "frozen_still": True, "others_progress": True, "resumed": True,
        "all_done": True, "ledger": GOOD_LEDGER,
    },
    "reboot": {"new_boot_admitted": True, "undecided": [], "live_after": [], "ledger": GOOD_LEDGER,
               "decisions": {"held": "relaunch", "waiting": "requeue"}},
    "clock": {
        "status_ok": True, "status_err": "", "bad_elapsed": [], "reused_reaped": True, "reused_job_live": [],
        "admitted": True, "ledger": GOOD_LEDGER,
    },
}

GOOD["kill9-units"] = GOOD["kill9"]


def setter(**kw):
    return lambda o: o.update(kw)


PLANTS = {
    "kill9": [
        (setter(waiter_ticket_reaped=False), "a waiting submitter's ticket is reaped"),
        (setter(lease_freed=False), "an admitted job's lease is freed at its driver's death"),
        (setter(next_admit_s=9.0), "the next job is admitted within one poll of the kill"),
        (setter(next_admit_s=None), "the next job is admitted within one poll of the kill"),
        (setter(after_storm_admitted=False), "killing blut mid-admission leaves the queue working"),
        (setter(live_after=["job-a"]), "killed jobs do not show as live"),
        (setter(running_without_driver=["job-a (state=running files=state)"]),
         "no killed job reads running for good with no driver on record (#243)"),
        (setter(units_left=["blut-cmd-blender-1"]), "no blender unit is left behind"),
        (setter(units_seen=[]), "the admitted job runs in its own blut-cmd-blender-* unit"),
    ] + LEDGER_PLANTS,
    "contention": [
        (lambda o: o["submitters"][0].update(exit=None), "no deadlock: every submitter exits"),
        (lambda o: o["submitters"][0].update(job=None), "no lost job: every submitter got a job id"),
        (lambda o: o["submitters"][1].update(job="job-s0"), "no duplicated job id"),
        (lambda o: o["ledger"]["events"].append({"event": "admit", "job_id": "job-s0", "at_ms": 2}),
         "no node admitted twice"),
        (lambda o: o["submitters"][0].update(runs=2), "no command ran twice"),
        (lambda o: o["submitters"][0].update(outcome="unexplained"),
         "every job ends admitted or refused with a reason"),
        (setter(lock_wait_p99_ms=2500.0), "ledger.lock waits stay bounded (p99 < 2 s, max < 15 s)"),
        (setter(lock_wait_max_ms=20000.0), "ledger.lock waits stay bounded (p99 < 2 s, max < 15 s)"),
        (setter(order_violations=["x passed y"]), "admission order follows the policy (class, then arrival)"),
    ] + LEDGER_PLANTS,
    "storms": [
        (lambda o: o["submitters"][0].update(exit=None), "every launch exits"),
        (lambda o: o["ledger"].update(events=[]), "no command runs without an admit record"),
        (lambda o: o["submitters"][0].update(state="running"), "every job ends in a terminal state"),
        (lambda o: o["submitters"][0].update(cancelled_at=1.0),
         "a job cancelled while it held its node does not finish its command"),
        (setter(newest_superseded=["t9"]), "the newest generation is never superseded"),
        (setter(cancel_errors=1), "blut cancel answers during the storm"),
    ] + LEDGER_PLANTS,
    "limits": [
        (setter(hog_exit=0), "the over-allocating job fails"),
        (setter(oom_in_unit=False), "it was OOM-killed inside its own unit"),
        (setter(sibling_ok=False), "its sibling survives"),
        (setter(probe_ok=False), "a batch CPU hog does not starve the S6 probe beyond its SLO"),
    ] + LEDGER_PLANTS,
    "disk-full": [
        (setter(full_exit=0), "a launch on a full admission dir fails"),
        (setter(full_clear=False), "the error is clear (names ENOSPC or the path)"),
        (setter(partial=["partial tickets/x.json"]), "no partial ledger record is left"),
        (setter(jobs_full_clear=False), "a launch on a full job dir fails clearly"),
        (setter(recovered_exit=75), "the queue recovers once space returns"),
        (setter(tmp_left=["tickets/.1.json.2.tmp"]), "a failed entry write leaves no temp file behind"),
        (setter(lock_free=False), "ledger.lock is free at the end"),
    ],
    "corrupt": [
        (setter(events_garbage_exit=1), "a garbage or truncated events.jsonl line does not stop admission"),
        (setter(events_appended_clean=False), "new events are appended on a line of their own"),
        (setter(unknown_kind_status_ok=False), "an unknown event kind does not stop the readers"),
        (setter(entry_garbage_exit=1), "a garbage ticket or lease file does not stop admission"),
        (setter(unknown_key_exit=0), "a broker.toml with an unknown key is refused, naming the file"),
        (setter(unknown_key_names_file=False), "a broker.toml with an unknown key is refused, naming the file"),
        (setter(missing_admit=False), "a missing reading with on_missing = admit admits"),
        (setter(error_holds=False), "an error reading with on_error = hold holds, naming the rule"),
        (setter(error_admit=False), "an error reading with on_error = admit admits"),
        (setter(stateless_live=["20260618-070000-000000002"]),
         "a job dir without a state file is not shown live (#193)"),
    ],
    "readings": [
        (setter(gpu_held=False), "a GPU holder reading holds ci, naming the rule"),
        (setter(gpu_lift_s=5.0), "the hold lifts within one poll of the reading clearing"),
        (setter(pressure_batch_held=False), "a pressure rule for batch holds batch"),
        (setter(pressure_interactive_ok=False), "and leaves interactive alone"),
        (setter(per_core_missing_holds=False), "a per-core limit with no cpu_count follows on_missing"),
        (setter(eval_agrees=False), "queue rules --eval agrees with admission"),
    ],
    "pause": [
        (setter(pause_exit=1), "blut pause succeeds"),
        (setter(frozen_still=False), "the paused job stops making progress"),
        (setter(others_progress=False), "other running jobs keep running"),
        (setter(resumed=False), "blut unpause resumes it"),
        (setter(all_done=False), "everything finishes"),
    ] + LEDGER_PLANTS,
    "reboot": [
        (setter(new_boot_admitted=False), "an earlier boot's lease does not block admission"),
        (setter(undecided=["job-a"]), "recover --dry-run decides every interrupted job"),
        (setter(decisions={"held": "fail", "waiting": "requeue"}),
         "the running job is relaunched and the waiting one requeued"),
        (setter(live_after=["job-a"]), "no interrupted job is shown running after recovery"),
        (lambda o: o["ledger"].update(bad_event_lines=["{"]), "events.jsonl parses line by line"),
    ],
    "clock": [
        (setter(status_ok=False), "queue status survives start times in the future and the past"),
        (setter(bad_elapsed=["j: -5"]), "no negative or absurd elapsed time is shown"),
        (setter(reused_reaped=False), "a lease whose lock is free is dead even if its pid is alive (PID reuse)"),
        (setter(reused_job_live=["2099"]), "a job whose driver pid was reused is not shown running"),
        (setter(admitted=False), "admission still works"),
    ] + LEDGER_PLANTS,
}
PLANTS["kill9-units"] = PLANTS["kill9"]


class PlantedDefects(unittest.TestCase):
    """Every check can fail: the probe is falsified, not only the guard."""

    def test_every_scenario_has_a_fixture_and_plants(self):
        self.assertEqual(set(GOOD), set(blender.SCENARIOS))
        self.assertEqual(set(PLANTS), set(blender.SCENARIOS))

    def test_good_observations_pass(self):
        for name, sc in blender.SCENARIOS.items():
            with self.subTest(scenario=name):
                checks = sc.check(copy.deepcopy(GOOD[name]))
                self.assertTrue(checks)
                failed = [c.name for c in checks if not c.ok]
                self.assertEqual(failed, [], f"{name}: a good observation failed {failed}")

    def test_each_plant_fails_its_check(self):
        for name, sc in blender.SCENARIOS.items():
            for i, (plant, expected) in enumerate(PLANTS[name]):
                with self.subTest(scenario=name, plant=i, check=expected):
                    obs = copy.deepcopy(GOOD[name])
                    plant(obs)
                    checks = sc.check(obs)
                    failed = [c.name for c in checks if not c.ok]
                    self.assertIn(expected, failed)
                    self.assertEqual(blender.verdict(blender.mark_known("nowhere", checks)), "fail")

    def test_no_check_is_silent(self):
        for name, sc in blender.SCENARIOS.items():
            with self.subTest(scenario=name):
                names = {c.name for c in sc.check(copy.deepcopy(GOOD[name]))}
                planted = {expected for _, expected in PLANTS[name]}
                self.assertEqual(names - planted, set(), f"{name}: checks no plant can fail")
                self.assertEqual(planted - names, set(), f"{name}: plants for checks that do not exist")


class OrderCheck(unittest.TestCase):
    """scenarios.order_violations, on hand-made ledgers."""

    CAP = {"cpu_millis": 2000, "pools": {"lic": 1}}

    @staticmethod
    def admit(job, at, cls, cpu=1000, lease=None, pools=None):
        return {"event": "admit", "job_id": job, "at_ms": at, "class": cls, "waited_ms": 0,
                "lease_id": lease or f"L-{job}", "grant": {"cpu_millis": cpu, "pools": pools or {}}}

    @staticmethod
    def ticket(cls, enq, seen, held=False, cpu=1000, pools=None, last=None):
        return {"enqueued_ms": enq, "seen_ms": seen, "last_ms": last if last is not None else 10**12,
                "held": held, "class": cls, "cpu_millis": cpu, "pools": pools or {}}

    def test_batch_taking_the_last_cpu_ahead_of_waiting_ci_is_a_violation(self):
        events = [self.admit("run", 0, "batch"), self.admit("x", 1000, "batch"), self.admit("y", 3000, "ci")]
        tickets = {"x": self.ticket("batch", 500, 520), "y": self.ticket("ci", 100, 120)}
        out = scenarios.order_violations(events, tickets, self.CAP)
        self.assertEqual(len(out), 1, out)
        self.assertIn("x", out[0])

    def test_passing_is_fine_while_the_ticket_ahead_still_fits(self):
        events = [self.admit("x", 1000, "batch"), self.admit("y", 3000, "ci")]
        tickets = {"x": self.ticket("batch", 500, 520), "y": self.ticket("ci", 100, 120)}
        self.assertEqual(scenarios.order_violations(events, tickets, self.CAP), [])

    def test_a_ticket_held_by_an_earlier_layer_reserves_nothing(self):
        events = [self.admit("run", 0, "batch"), self.admit("x", 1000, "batch"), self.admit("y", 3000, "ci")]
        tickets = {"x": self.ticket("batch", 500, 520), "y": self.ticket("ci", 100, 120, held=True)}
        self.assertEqual(scenarios.order_violations(events, tickets, self.CAP), [])

    def test_a_release_frees_its_grant(self):
        events = [self.admit("run", 0, "batch"), {"event": "release", "lease_id": "L-run", "at_ms": 900},
                  self.admit("x", 1000, "batch"), self.admit("y", 3000, "ci")]
        tickets = {"x": self.ticket("batch", 500, 520), "y": self.ticket("ci", 100, 120)}
        self.assertEqual(scenarios.order_violations(events, tickets, self.CAP), [])

    def test_a_withdrawn_ticket_reserves_nothing(self):
        # y's ticket went at 900 (superseded, cancelled): it was not waiting at 1000
        events = [self.admit("run", 0, "batch"), self.admit("x", 1000, "batch")]
        tickets = {"x": self.ticket("batch", 500, 520), "y": self.ticket("ci", 100, 120, last=900)}
        self.assertEqual(scenarios.order_violations(events, tickets, self.CAP), [])

    def test_a_never_admitted_ticket_still_waiting_counts(self):
        events = [self.admit("run", 0, "batch"), self.admit("x", 1000, "batch")]
        tickets = {"x": self.ticket("batch", 500, 520), "y": self.ticket("ci", 100, 120, last=5000)}
        self.assertEqual(len(scenarios.order_violations(events, tickets, self.CAP)), 1)

    def test_ageing_lets_an_old_batch_ticket_pass(self):
        aged = 700_000  # more than two 300 s steps: batch now outranks fresh ci
        events = [self.admit("run", 0, "batch"), self.admit("x", aged, "batch"), self.admit("y", aged + 3000, "ci")]
        tickets = {"x": self.ticket("batch", 1, 5), "y": self.ticket("ci", aged - 100, aged - 90)}
        self.assertEqual(scenarios.order_violations(events, tickets, self.CAP), [])

    def test_pool_slots_count(self):
        events = [self.admit("x", 1000, "batch", pools={"lic": 1}), self.admit("y", 3000, "ci", pools={"lic": 1})]
        tickets = {"x": self.ticket("batch", 500, 520, pools={"lic": 1}),
                   "y": self.ticket("ci", 100, 120, pools={"lic": 1})}
        self.assertEqual(len(scenarios.order_violations(events, tickets, self.CAP)), 1)


class Harness(unittest.TestCase):

    def test_list_names_every_scenario(self):
        out = subprocess.run(["bash", str(BLENDER / "run.sh"), "--list"], capture_output=True, text=True,
                             timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        listed = [line.split("\t")[0] for line in out.stdout.splitlines()]
        self.assertEqual(sorted(listed), sorted(blender.SCENARIOS))
        for line in out.stdout.splitlines():
            name, tier, invariant = line.split("\t")
            self.assertIn(tier, ("ci", "host"))
            self.assertTrue(invariant.strip(), name)

    def test_the_brief_is_covered(self):
        tiers = {sc.tier for sc in blender.SCENARIOS.values()}
        self.assertEqual(tiers, {"ci", "host"})
        for name in ("kill9", "contention", "storms", "limits", "disk-full", "corrupt", "readings", "pause",
                     "reboot", "clock"):
            self.assertIn(name, blender.SCENARIOS)

    def test_unknown_scenario_is_usage(self):
        env = dict(os.environ, BLUT_BIN=sys.executable)
        out = subprocess.run([sys.executable, str(BLENDER / "blender.py"), "nope"], capture_output=True,
                             text=True, env=env, timeout=60)
        self.assertEqual(out.returncode, 2)
        self.assertIn("unknown scenario", out.stderr)

    def test_no_binary_is_usage(self):
        env = dict(os.environ, BLUT_BIN="/nonexistent/blut")
        out = subprocess.run([sys.executable, str(BLENDER / "blender.py"), "corrupt"], capture_output=True,
                             text=True, env=env, timeout=60)
        self.assertEqual(out.returncode, 2)

    def test_verdicts_and_summary(self):
        ok, bad = blender.check("a", True), blender.check("b", False)
        self.assertEqual(blender.verdict([ok]), "pass")
        self.assertEqual(blender.verdict([ok, bad]), "fail")
        self.assertEqual(blender.verdict([]), "error")
        bad.known = "#1"
        self.assertEqual(blender.verdict([ok, bad]), "known")
        sc = next(iter(blender.SCENARIOS.values()))
        recs = [blender.record(sc, "pass", [ok], {}, 1.0), blender.record(sc, "fail", [bad], {}, 1.0)]
        summary = blender.summarize(recs, "blut")
        self.assertEqual(summary["schema"], blender.SUMMARY_SCHEMA)
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["counts"], {"pass": 1, "fail": 1})
        self.assertEqual(summary["failed_checks"][0]["name"], "b")
        self.assertTrue(blender.summarize(recs[:1], "blut")["ok"])

    def test_known_defects_name_real_checks(self):
        for (name, check_name), issue in {**blender.KNOWN_DEFECTS, **blender.RACY_DEFECTS}.items():
            with self.subTest(scenario=name, check=check_name):
                self.assertIn(name, blender.SCENARIOS)
                checks = blender.SCENARIOS[name].check(copy.deepcopy(GOOD[name]))
                self.assertIn(check_name, {c.name for c in checks})
                self.assertRegex(issue, r"^#\d+$")


def blut_binary():
    found = blender.find_blut()
    return found if found and os.access(found, os.X_OK) else None


@unittest.skipUnless(blut_binary(), "no blut binary: set BLUT_BIN or cargo build --example blut_cli")
class CiSubset(unittest.TestCase):
    """The ci-tier scenarios against a real blut, containment off."""

    def run_scenario(self, name):
        sc = blender.SCENARIOS[name]
        with tempfile.TemporaryDirectory(prefix="blender-test-") as scratch:
            rec = blender.run_one(sc, blut_binary(), Path(scratch))
        failed = [c for c in rec["checks"] if not c["ok"]]
        self.assertIn(rec["status"], ("pass", "known"), json.dumps(rec, indent=1)[:4000])
        known = {c for (n, c) in blender.KNOWN_DEFECTS if n == name}
        # A filed defect that no longer reproduces: drop its KNOWN_DEFECTS
        # entry. RACY_DEFECTS reproduce only when their race is hit.
        self.assertEqual(known - {c["name"] for c in failed}, set(), "a known defect no longer reproduces")

    def test_corrupt(self):
        self.run_scenario("corrupt")

    def test_readings(self):
        self.run_scenario("readings")

    def test_kill9(self):
        self.run_scenario("kill9")

    def test_contention(self):
        self.run_scenario("contention")

    def test_storms(self):
        self.run_scenario("storms")

    def test_reboot(self):
        self.run_scenario("reboot")

    def test_clock(self):
        self.run_scenario("clock")

    def test_every_ci_scenario_is_run_here(self):
        ci = {n for n, sc in blender.SCENARIOS.items() if sc.tier == "ci"}
        here = {m[len("test_"):] for m in dir(self) if m.startswith("test_") and m != "test_every_ci_scenario_is_run_here"}
        self.assertEqual(ci, here)


if __name__ == "__main__":
    unittest.main()
