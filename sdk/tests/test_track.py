# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Brian Lam
"""``blut_sdk.track``: CONTRACT.md §9 to §12 from Python.

The wire is pinned twice: the reference script must print the engine's golden
byte for byte, and a standalone run must write the records the engine makes of
that golden (``track_stream_v1.expected.jsonl``) except where §11 says the SDK
differs (``source``/``origin`` ``sdk``, no ``attempt``).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import blut_sdk
import blut_sdk.track as track
from blut_sdk.tests import parity

REPO = Path(__file__).resolve().parents[2]
ENGINE_GOLDEN = REPO / "tests" / "contract" / "track_stream_v1.golden.jsonl"
ENGINE_EXPECTED = REPO / "tests" / "contract" / "track_stream_v1.expected.jsonl"
FIXTURE = Path(parity.__file__).parent / "fixtures" / "track_stream_v1.jsonl"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for key in list(os.environ):
        if key.startswith("BLUT_") or key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
            monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)
    yield
    if track.run is not None:
        track.run.finish()
    assert track.run is None


def lines(captured: str) -> list[str]:
    return [line for line in captured.splitlines() if line]


def records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def under_blut(monkeypatch, **extra: str) -> None:
    monkeypatch.setenv("BLUT_TRACK", "1")
    for key, value in extra.items():
        monkeypatch.setenv(key, value)


# -- parity with the engine ---------------------------------------------------


def test_fixture_is_the_engine_golden_byte_for_byte():
    assert ENGINE_GOLDEN.is_file(), "run from the repository"
    assert FIXTURE.read_bytes() == ENGINE_GOLDEN.read_bytes()


def test_contract_reference_script_reproduces_the_fixture():
    script = parity.contract_reference_script(REPO / "CONTRACT.md")
    assert script, "CONTRACT.md §12 has no python block"
    assert script == parity.TRACK_REFERENCE_SCRIPT
    assert parity.run_track_reference(script) == FIXTURE.read_bytes()


def test_standalone_writes_the_records_the_engine_makes(monkeypatch, tmp_path):
    # Line n of the golden is read at 1765400000000 + 1000·n (CONTRACT.md §12);
    # the standalone run has no BLUT_CONTRACT line, so its clock starts at n = 2.
    ticks = iter(range(1765400002000, 1765400100000, 1000))
    monkeypatch.setattr(track, "_now_ms", lambda: next(ticks))
    script = parity.TRACK_REFERENCE_SCRIPT.replace(
        'project="demo",', f'project="demo", dir={str(tmp_path)!r}, id="r1", job_type="train",'
    )
    exec(compile(script, "<reference>", "exec"), {})
    track_dir = tmp_path / "r1" / "track"

    expected_metrics, expected_params = [], []
    for line in ENGINE_EXPECTED.read_text().splitlines():
        rec = json.loads(line)
        rec.pop("attempt", None)
        if rec.get("source") == "metric":
            rec["source"] = "sdk"
        if rec.get("origin") == "trainer":
            rec["origin"] = "sdk"
        target = expected_params if rec["kind"] in ("params", "identity") else expected_metrics
        target.append(json.dumps(rec, separators=(",", ":")))
    assert (track_dir / "metrics.jsonl").read_text().splitlines() == expected_metrics
    assert (track_dir / "params.jsonl").read_text().splitlines() == expected_params


def test_standalone_params_carry_the_engines_mark(tmp_path):
    """EMIT-S1: a config whose ``data_class`` the engine reads as restricted
    gives a params record marked restricted, as the engine's would be; every
    other record says it is not (docs/EXPORT_BOUNDARY.md §9)."""
    cases = [
        ({"lr": 0.1}, False),
        ({"lr": 0.1, "data_class": "public"}, False),
        ({"lr": 0.1, "data_class": " Internal\n"}, False),
        ({"lr": 0.1, "data_class": "restricted"}, True),
        ({"lr": 0.1, "data_class": "phi"}, True),
        ({"lr": 0.1, "data_class": None}, True),
        ({"lr": 0.1, "data_class": {"x": 1}}, True),
        ({"lr": 0.1, "update": {"data_class": "RESTRICTED"}}, True),
        # Stricter than the engine, which trims Unicode white space too.
        ({"lr": 0.1, "data_class": "\u00a0public"}, True),
    ]
    for n, (config, marked) in enumerate(cases):
        run = track.init(project="p", dir=str(tmp_path), id=f"r{n}", config=config)
        run.log({"loss": 1.0}, step=1)
        run.finish()
        params = (tmp_path / f"r{n}" / "track" / "params.jsonl").read_text().splitlines()
        assert json.loads(params[0])["restricted"] is marked, config
        metrics = (tmp_path / f"r{n}" / "track" / "metrics.jsonl").read_text().splitlines()
        assert all(json.loads(line)["restricted"] is False for line in metrics), config


# -- values ------------------------------------------------------------------


def test_bools_dropped_nonfinite_as_strings_nested_flattened(monkeypatch, capfd):
    under_blut(monkeypatch)
    track.init(project="p")
    track.log({"a": True, "b": float("nan"), "c": {"d": 1, "e": {"f": float("-inf")}}}, step=1)
    track.finish()
    out = lines(capfd.readouterr().out)
    assert out == [
        "BLUT_CONTRACT 1",
        'BLUT_METRIC {"b":"nan","c/d":1,"c/e/f":"-inf","step":1}',
    ]


def test_non_increasing_explicit_step_is_warned_and_dropped(monkeypatch, capfd):
    under_blut(monkeypatch)
    track.init()
    track.log({"x": 1.0}, step=5)
    with pytest.warns(track.TrackWarning, match="not greater"):
        track.log({"x": 2.0}, step=5)
    with pytest.warns(track.TrackWarning, match="not greater"):
        track.log({"x": 3.0}, step=4)
    track.log({"x": 4.0}, step=6)
    track.finish()
    assert lines(capfd.readouterr().out)[1:] == [
        'BLUT_METRIC {"step":5,"x":1.0}',
        'BLUT_METRIC {"step":6,"x":4.0}',
    ]


def test_media_is_skipped_with_one_warning_per_key(monkeypatch, capfd):
    under_blut(monkeypatch)
    track.init()

    class Image:  # what wandb.Image looks like to us: not a number
        pass

    with pytest.warns(track.TrackWarning) as caught:
        for step in range(3):
            track.log({"img": Image(), "table": "text", "loss": 0.5}, step=step)
    assert len(caught) == 2
    assert {str(w.message).split()[0] for w in caught} == {"'img'", "'table'"}
    track.finish()
    assert lines(capfd.readouterr().out)[1] == 'BLUT_METRIC {"loss":0.5,"step":0}'


def test_rank_one_and_disabled_are_no_ops(monkeypatch, capfd, tmp_path):
    under_blut(monkeypatch, RANK="1")
    r = track.init(project="p", config={"a": 1})
    r.log({"x": 1.0})
    r.summary["s"] = 1
    r.identity(git_sha="x")
    r.finish()
    monkeypatch.delenv("BLUT_TRACK")
    monkeypatch.setenv("RANK", "1")
    track.init(dir=str(tmp_path / "rank1"))
    track.log({"x": 1.0})
    track.finish()
    monkeypatch.delenv("RANK")
    d = track.init(dir=str(tmp_path / "off"), mode="disabled", config={"a": 1})
    d.log({"x": 1.0})
    assert d.config["a"] == 1 and d.disabled
    d.finish()
    assert capfd.readouterr().out == ""
    assert not (tmp_path / "rank1").exists()
    assert not (tmp_path / "off").exists()
    assert not (tmp_path / "blut-runs").exists()


def test_rank_zero_logs(monkeypatch, capfd):
    under_blut(monkeypatch, RANK="0")
    track.init()
    track.log({"x": 1.0})
    track.finish()
    assert lines(capfd.readouterr().out) == ["BLUT_CONTRACT 1", 'BLUT_METRIC {"step":0,"x":1.0}']


# -- steps, commit, summary ----------------------------------------------------


def test_implicit_steps_and_commit_false(monkeypatch, capfd):
    under_blut(monkeypatch)
    r = track.init()
    track.log({"a": 1.0})
    track.log({"b": 2.0}, commit=False)
    track.log({"c": 3.0})
    track.log({"d": 4.0}, step=10, commit=False)
    track.log({"e": 5.0}, step=10)
    track.log({"f": 6.0}, step=12, commit=False)
    assert r.step == 11
    track.finish()  # commits what is held
    assert lines(capfd.readouterr().out)[1:] == [
        'BLUT_METRIC {"a":1.0,"step":0}',
        'BLUT_METRIC {"b":2.0,"c":3.0,"step":1}',
        'BLUT_METRIC {"d":4.0,"e":5.0,"step":10}',
        'BLUT_METRIC {"f":6.0,"step":12}',
    ]


def test_coordinates_and_labels(monkeypatch, capfd):
    under_blut(monkeypatch)
    track.init()
    track.log({"epoch": 2.0, "total": 100, "kind": "epoch", "phase": "val", "acc": 0.5}, step=3)
    with pytest.warns(track.TrackWarning) as caught:
        track.log({"epoch": 2.5, "phase": 7}, step=4)
    assert len(caught) == 2
    track.finish()
    out = lines(capfd.readouterr().out)
    assert out[1] == 'BLUT_METRIC {"acc":0.5,"epoch":2,"kind":"epoch","phase":"val","step":3,"total":100}'
    assert out[2] == 'BLUT_METRIC {"step":4}'


def test_define_metric_summary_and_explicit_summary_wins(monkeypatch, capfd):
    under_blut(monkeypatch)
    r = track.init()
    track.define_metric("val/*", summary="max")
    track.define_metric("loss", summary="min")
    for step, (loss, acc) in enumerate([(3.0, 0.1), (1.0, 0.5), (2.0, 0.4)]):
        track.log({"loss": loss, "val": {"acc": acc}}, step=step)
    r.summary["loss"] = 9.0
    r.summary["flag"] = True
    r.summary["inf"] = float("inf")
    with pytest.raises(ValueError):
        track.define_metric("x", summary="median")
    track.finish()
    assert lines(capfd.readouterr().out)[-1] == 'BLUT_SUMMARY {"inf":"inf","loss":9.0,"val/acc":0.5}'


def test_config_proxy(monkeypatch, capfd):
    import argparse

    under_blut(monkeypatch)
    r = track.init(config=argparse.Namespace(lr=0.1, net={"w": 2}))
    r.config["bs"] = 8
    r.config.seed = 3
    track.config.update({"x": float("nan")}, y=1)
    assert r.config.lr == 0.1 and track.config["bs"] == 8 and dict(r.config)["seed"] == 3
    assert track.summary is r.summary
    track.finish()
    assert lines(capfd.readouterr().out)[1:] == [
        'BLUT_PARAMS {"lr":0.1,"net":{"w":2}}',
        'BLUT_PARAMS {"bs":8}',
        'BLUT_PARAMS {"seed":3}',
        'BLUT_PARAMS {"x":"nan","y":1}',
    ]


def test_identity_drops_unknown_and_mistyped_keys(monkeypatch, capfd):
    under_blut(monkeypatch)
    track.init()
    with pytest.warns(track.TrackWarning):
        track.identity(git_sha="abc", checkpoint_sha256=["d1"], color="red", ledger_rows="r1")
    track.finish()
    assert lines(capfd.readouterr().out)[1] == 'BLUT_IDENTITY {"checkpoint_sha256":["d1"],"git_sha":"abc"}'


# -- identity of the run -------------------------------------------------------


def test_under_blut_id_is_the_job_id_and_dir_the_run_dir(monkeypatch, capfd):
    under_blut(monkeypatch, BLUT_JOB_ID="20261210-101010-000000001", BLUT_RUN_DIR="/x/run")
    with pytest.warns(track.TrackWarning, match="BLUT_JOB_ID"):
        r = track.init(id="mine", resume="allow")
    assert r.id == "20261210-101010-000000001"
    assert r.dir == "/x/run"
    r.finish()
    assert not Path("blut-runs").exists()


def test_two_standalone_inits_in_the_same_second_get_different_uids(monkeypatch, tmp_path):
    monkeypatch.setattr(track.time, "time_ns", lambda: 1765400000123456789)
    a = track.init(dir=str(tmp_path))
    track.log({"x": 1.0})
    b = track.init(dir=str(tmp_path))  # finishes a first
    track.log({"x": 2.0})
    track.finish()
    assert a.id != b.id
    assert a.id.startswith(f"{1765400000123456789:016x}") and len(a.id) == 24
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([a.id, b.id])
    for r in (a, b):
        (rec,) = records(Path(r.dir) / "track" / "metrics.jsonl")
        assert rec["source"] == "sdk" and rec["seq"] == 0 and rec["stage"] == "main"


def test_standalone_default_root_and_resume_continues(tmp_path):
    r = track.init(id="run-a")
    assert Path(r.dir) == tmp_path / "blut-runs" / "run-a"
    track.log({"x": 1.0})
    track.log({"x": 2.0})
    track.finish()
    with pytest.raises(ValueError):
        track.init(id="run-a", resume="never")
    with pytest.raises(ValueError):
        track.init(id="run-b", resume="must")
    # A crash left a torn last line.
    metrics = tmp_path / "blut-runs" / "run-a" / "track" / "metrics.jsonl"
    with metrics.open("a") as fh:
        fh.write('{"kind":"metr')
    track.init(id="run-a", resume="must")
    track.log({"x": 3.0})
    with pytest.warns(track.TrackWarning):
        track.log({"x": 4.0}, step=1)
    track.finish()
    text = metrics.read_text().splitlines()
    assert text[2] == '{"kind":"metr'
    last = json.loads(text[3])
    assert (last["seq"], last["step"], last["values"]) == (2, 2, {"x": 3.0})
    assert len(text) == 4


def test_log_before_init_raises():
    with pytest.raises(RuntimeError, match="init"):
        track.log({"x": 1.0})
    track.finish()  # a no-op without a run


# -- drop-in for LamQuant's wandb calls ----------------------------------------


def test_lamquant_call_shape(monkeypatch, tmp_path):
    """The calls train_joint.py and train_4state_controller.py make on wandb."""
    import blut_sdk.track as wandb

    assert blut_sdk.track is wandb
    monkeypatch.setenv("WANDB_MODE", "offline")
    log_dir = tmp_path / "logs"
    wandb_run = wandb.init(
        project=os.environ.get("WANDB_PROJECT", "lamquant"),
        name="run_42",
        config={"epochs": 3, "optimizer": {"name": "soap"}},
        tags=["joint", "student", "tier5", "cfg"],
        mode=os.environ.get("WANDB_MODE", "offline"),
        dir=str(log_dir),
    )
    for epoch in range(3):
        d = {"loss": 1.0 / (epoch + 1), "alpha": [1, 2], "note": "x", "ok": True}
        scalars = {k: v for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        wandb_run.log(scalars, step=epoch + 1)
    wandb_run.finish()
    assert wandb_run.name == "run_42" and wandb_run.tags == ("joint", "student", "tier5", "cfg")
    (run_dir,) = log_dir.iterdir()
    points = records(run_dir / "track" / "metrics.jsonl")
    assert [(p["step"], p["values"]["loss"]) for p in points] == [(1, 1.0), (2, 0.5), (3, 1 / 3)]
    (params,) = records(run_dir / "track" / "params.jsonl")
    assert params["origin"] == "sdk"
    assert params["params"] == {"epochs": 3, "optimizer.name": "soap"}


def test_script_without_finish_prints_its_summary_at_exit(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("BLUT_") and k != "RANK"}
    env.update(BLUT_TRACK="1", PYTHONPATH=str(Path(track.__file__).parents[1]))
    script = "import blut_sdk.track as t\nr = t.init()\nt.log({'x': 1.5})\nr.summary['best'] = 2\n"
    out = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, check=True, timeout=60
    ).stdout.decode()
    assert lines(out) == [
        "BLUT_CONTRACT 1",
        'BLUT_METRIC {"step":0,"x":1.5}',
        'BLUT_SUMMARY {"best":2}',
    ]


def test_track_module_is_stdlib_only():
    """``dependencies = []``: the module imports nothing outside the stdlib."""
    import ast

    tree = ast.parse(Path(track.__file__).read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            imported.add(node.module.split(".")[0])
    assert imported <= set(sys.stdlib_module_names) | {"__future__"}, imported
