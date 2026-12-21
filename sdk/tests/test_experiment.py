# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Brian Lam
"""``blut_sdk.Experiment`` against a fake ``blut`` (fixtures/fake_blut).

The fake answers with copies of the engine's goldens, and the parity gate
checks the copies, so what these tests parse is what the engine prints.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import blut_sdk
from blut_sdk import Experiment, ExperimentError, NotComparable, SubmitRefused, WaitTimeout
from blut_sdk import experiment as experiment_mod
from blut_sdk.tests import parity

SDK = Path(__file__).resolve().parents[1]
REPO = SDK.parent
FAKE_DIR = Path(__file__).resolve().parent / "fixtures" / "fake_blut"
FAKE = FAKE_DIR / "blut"

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the fake blut is a POSIX script"
)


@pytest.fixture
def log(monkeypatch, tmp_path):
    for key in list(os.environ):
        if key.startswith(("BLUT_", "FAKE_BLUT_")):
            monkeypatch.delenv(key)
    path = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_BLUT_LOG", str(path))
    return path


def calls(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def argvs(path: Path) -> list[list[str]]:
    return [c["argv"] for c in calls(path)]


def golden(name: str):
    return json.loads((FAKE_DIR / name).read_text())


def exp(**kw) -> Experiment:
    return Experiment("digits", binary=FAKE, **kw)


# -- the binary --------------------------------------------------------------


def test_binary_from_argument_then_env_then_blut(monkeypatch, log):
    monkeypatch.setenv("BLUT_BIN", "/opt/lqt")
    assert Experiment("digits", binary="mine").binary == "mine"
    assert Experiment("digits").binary == "/opt/lqt"
    monkeypatch.delenv("BLUT_BIN")
    assert Experiment("digits").binary == "blut"


def test_env_binary_is_run(monkeypatch, log):
    monkeypatch.setenv("BLUT_BIN", str(FAKE))
    Experiment("digits").board()
    assert argvs(log) == [["exp", "board", "digits", "--json"]]


def test_a_missing_binary_says_how_to_fix_it(log, tmp_path):
    with pytest.raises(ExperimentError, match="BLUT_BIN"):
        Experiment("digits", binary=tmp_path / "no-such-blut").board()


# -- each verb: argv and parsed JSON ------------------------------------------


def test_arm_new_argv_and_report(log):
    report = exp().arm_new(
        "wide",
        hypothesis="a wider layer learns more",
        from_="@champion",
        set={"width": 8, "act": "relu", "bn": True},
        overrides=["+extra=1", "~old"],
        seeds=[1, 2],
        tags=["capacity"],
        author="ana",
        control=True,
        revive="the bug is fixed",
        resolve=True,
        dry_run=True,
        no_gpu=True,
        run_secs=30,
    )
    assert argvs(log) == [
        [
            "exp", "arm", "new", "digits", "wide",
            "--hypothesis", "a wider layer learns more",
            "--from", "@champion",
            "--set", "width=8", "--set", "act=relu", "--set", "bn=true",
            "--override", "+extra=1", "--override", "~old",
            "--seed-list", "1,2",
            "--tag", "capacity",
            "--author", "ana",
            "--control",
            "--revive", "the bug is fixed",
            "--resolve", "--dry-run", "--no-gpu", "--run-secs", "30",
            "--json",
        ]
    ]
    assert report == golden("arm_new.json")
    assert report["resolved"]["schema"] == "blut.arm-resolved/v1"


def test_arm_new_command_goes_last_after_double_dash(log, tmp_path):
    exp(dir=tmp_path / "specs").arm_new(
        "s", hypothesis="h", seeds=3, agent="bot", command=["python", "train.py", "--lr", "1"],
        no_preflight=True,
    )
    assert argvs(log)[0] == [
        "exp", "arm", "new", "digits", "s", "--hypothesis", "h",
        "--dir", str(tmp_path / "specs"),
        "--seeds", "3", "--agent", "bot", "--no-preflight", "--json",
        "--", "python", "train.py", "--lr", "1",
    ]


def test_arm_new_script_and_set_strings(log):
    exp(tenant="lab/dev").arm_new("s", hypothesis="h", script="train.py", set=["lr=0.1"])
    assert argvs(log)[0] == [
        "exp", "arm", "new", "digits", "s", "--hypothesis", "h",
        "--tenant", "lab/dev", "--set", "lr=0.1", "--script", "train.py", "--json",
    ]


def test_arm_new_keeps_preflight_lines(monkeypatch, log):
    monkeypatch.setenv("FAKE_BLUT_PREFLIGHT", "1")
    report = exp().arm_new("wide", hypothesis="h")
    assert report["_preflight_output"] == "preflight of wide: passed"
    assert report["arm"] == "wide"


def test_arm_new_keeps_preflight_lines_from_stderr(monkeypatch, log):
    monkeypatch.setenv("FAKE_BLUT_PREFLIGHT", "stderr")
    report = exp().arm_new("wide", hypothesis="h")
    assert report["_preflight_output"] == "preflight of wide: passed\n  Warn: slow"
    assert report["arm"] == "wide"


def test_seeds_refuses_a_bool(log):
    with pytest.raises(TypeError):
        exp().arm_new("wide", hypothesis="h", seeds=True)
    assert argvs(log) == []


def test_submit_argv_and_report(log):
    report = exp().submit(["wide", "deep"], seeds=3, rerun=True, reason="flaky disk",
                          no_preflight=True, foreground=True, timeout=60)
    assert argvs(log) == [
        [
            "exp", "submit", "digits", "wide", "deep", "--seeds", "3", "--rerun",
            "--reason", "flaky disk", "--no-preflight", "--foreground",
            "--no-follow", "--json",
        ]
    ]
    expected = golden("submit_report.json")
    expected.pop("refused")
    assert report == expected


def test_submit_one_arm_as_a_string(log):
    exp().submit("wide")
    assert argvs(log)[0] == ["exp", "submit", "digits", "wide", "--no-follow", "--json"]


def test_submit_refused_raises_with_the_report(monkeypatch, log):
    monkeypatch.setenv("FAKE_BLUT_SUBMIT", "refused")
    with pytest.raises(SubmitRefused) as caught:
        exp().submit(["wide"])
    report = caught.value.report
    assert report == golden("submit_report.json")
    assert report["queued"] == ["digits.wide.s0", "digits.wide.s1"]
    assert report["refused"][1] == ["digits.deep.s1", "not_comparable"]
    assert caught.value.returncode == 1
    assert "refused" in caught.value.stderr


def test_board_argv_and_json(log):
    board = exp(tenant="default").board(all_revisions=True)
    assert argvs(log) == [
        ["exp", "board", "digits", "--tenant", "default", "--all-revisions", "--json"]
    ]
    assert board == golden("board.json")
    assert board["schema"] == "blut.exp-board/v1"


def test_verdict_argv_and_json(log):
    verdict = exp().verdict("conv")
    assert argvs(log) == [["exp", "verdict", "digits", "conv", "--json"]]
    assert verdict == golden("exp_verdict_v1.json")


def test_verdict_recompute_flag(log):
    exp().verdict("conv", recompute=True)
    assert argvs(log)[0] == ["exp", "verdict", "digits", "conv", "--recompute", "--json"]


def test_verdict_exit_3_raises_not_comparable(log):
    with pytest.raises(NotComparable) as caught:
        exp().verdict("apart")
    err = caught.value
    assert err.returncode == 3
    assert err.verdict == golden("exp_verdict_v1.json")
    assert "not comparable" in err.stderr
    assert isinstance(err, ExperimentError)


def test_use_argv_and_json(log):
    champion = exp().use()
    arm = exp().use("conv", seed=2)
    assert argvs(log) == [
        ["exp", "use", "digits", "--json"],
        ["exp", "use", "digits", "conv", "--seed", "2", "--json"],
    ]
    assert champion["alias"] == "digits@champion"
    assert arm["alias"] == "digits@conv"


def test_use_seed_needs_an_arm(log):
    with pytest.raises(ValueError):
        exp().use(seed=1)


def test_other_exit_codes_raise_experiment_error(log):
    # The fake exits 2 for a verb it does not know, as the engine does for a
    # usage error.
    e = exp()
    with pytest.raises(ExperimentError) as caught:
        e._json(["nonsense"], timeout=None)
    assert caught.value.returncode == 2
    assert not isinstance(caught.value, NotComparable)


def test_dir_named_after_the_experiment_sets_blut_exp_dir(log, tmp_path):
    spec = tmp_path / "experiments" / "digits"
    exp(dir=spec).board()
    exp(dir=tmp_path / "elsewhere").board()
    first, second = calls(log)
    assert first["env"] == {"BLUT_EXP_DIR": str(tmp_path / "experiments")}
    assert second["env"] == {}


# -- wait --------------------------------------------------------------------


def test_wait_returns_when_the_arms_trials_have_ended(log):
    # ctrl's one trial is scored in the golden board.
    board = exp().wait(["ctrl"], timeout=10, interval=0.01)
    assert board == golden("board.json")
    assert argvs(log) == [["exp", "board", "digits", "--json"]]


def test_wait_polls_until_nothing_is_unfinished(monkeypatch, log):
    monkeypatch.setenv("FAKE_BLUT_LIVE_BOARDS", "2")
    board = exp().wait(timeout=30, interval=0.01)
    assert len(argvs(log)) == 3
    states = {t["state"] for a in board["arms"] for t in a["trials"]}
    assert not states & experiment_mod.UNFINISHED_TRIAL_STATES


def test_wait_times_out_with_the_unfinished_trials(log):
    with pytest.raises(WaitTimeout) as caught:
        exp().wait(["conv", "wide"], timeout=0.3, interval=0.05)
    err = caught.value
    assert err.board == golden("board.json")
    assert sorted(err.unfinished) == [
        ("digits.conv.s2", "running"),
        ("digits.wide.s1", "awaiting_approval"),
    ]
    assert len(argvs(log)) >= 2


def test_wait_refuses_an_arm_not_on_the_board(log):
    with pytest.raises(ExperimentError, match="no arm nope"):
        exp().wait(["nope"], timeout=10, interval=0.01)


def test_a_slow_command_times_out(monkeypatch, log):
    monkeypatch.setenv("FAKE_BLUT_SLEEP", "5")
    e = Experiment("digits", binary=FAKE, timeout=0.3)
    with pytest.raises(ExperimentError, match="did not finish"):
        e.board()


def test_wait_timeout_bounds_a_slow_board(monkeypatch, log):
    monkeypatch.setenv("FAKE_BLUT_SLEEP", "5")
    with pytest.raises(WaitTimeout) as caught:
        exp().wait(timeout=0.2, interval=0.05)
    assert caught.value.board is None


# -- no shell ----------------------------------------------------------------


def test_every_call_is_an_argv_list_with_a_timeout_and_no_shell(monkeypatch, log):
    seen = []
    real = subprocess.run

    def spy(*args, **kwargs):
        seen.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(experiment_mod.subprocess, "run", spy)
    e = exp()
    e.arm_new("wide", hypothesis="h")
    e.submit(["wide"])
    e.board()
    e.wait(["ctrl"], timeout=5)
    e.verdict("conv")
    e.use()
    assert len(seen) == 6
    for args, kwargs in seen:
        assert isinstance(args[0], list) and all(isinstance(a, str) for a in args[0])
        assert kwargs.get("shell", False) is False
        assert kwargs["timeout"] is not None and kwargs["timeout"] > 0


def test_shell_characters_reach_the_engine_as_one_argument(log, tmp_path):
    marker = tmp_path / "pwned"
    nasty = f"x; touch {marker} && echo $(id)"
    Experiment(nasty, binary=FAKE).board()
    assert argvs(log) == [["exp", "board", nasty, "--json"]]
    assert not marker.exists()


# -- the package -------------------------------------------------------------


def test_exported_from_the_package():
    for name in ("Experiment", "ExperimentError", "NotComparable", "SubmitRefused", "WaitTimeout"):
        assert name in blut_sdk.__all__
        assert getattr(blut_sdk, name) is getattr(experiment_mod, name)


def test_the_sdk_keeps_no_dependencies():
    tomllib = pytest.importorskip("tomllib")
    project = tomllib.loads((SDK / "pyproject.toml").read_text())["project"]
    assert project["dependencies"] == []


def test_experiment_imports_only_the_standard_library():
    source = Path(experiment_mod.__file__).read_text()
    imports = {
        line.split()[1].split(".")[0]
        for line in source.splitlines()
        if line.startswith(("import ", "from ")) and not line.startswith("from __future__")
    }
    assert imports <= set(sys.stdlib_module_names), imports - set(sys.stdlib_module_names)


# -- parity with the engine ---------------------------------------------------


def test_the_fake_answers_are_the_engine_goldens():
    assert parity.FAKE_BLUT == FAKE_DIR
    assert parity.experiment_golden_mismatches() == []


def test_the_parity_check_catches_a_planted_change(tmp_path):
    repo = tmp_path / "repo"
    for _, engine in parity.EXPERIMENT_GOLDENS:
        (repo / engine).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / engine, repo / engine)
    assert parity.experiment_golden_mismatches(FAKE_DIR, repo) == []
    for _, engine in parity.EXPERIMENT_GOLDENS:
        target = repo / engine
        original = target.read_bytes()
        target.write_bytes(original.replace(b'"', b"'", 1))
        bad = parity.experiment_golden_mismatches(FAKE_DIR, repo)
        assert bad == [next(f"{f} differs from {e}" for f, e in parity.EXPERIMENT_GOLDENS if e == engine)]
        target.write_bytes(original)
    (repo / parity.EXPERIMENT_GOLDENS[0][1]).unlink()
    assert len(parity.experiment_golden_mismatches(FAKE_DIR, repo)) == 1
