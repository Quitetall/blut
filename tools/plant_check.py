#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Plant each known export-boundary bug and require the test that guards it
to fail (docs/EXPORT_BOUNDARY.md §15, "Plant tests in CI").

A guard that cannot fail is not a guard. Each plant below edits the shipped
code the way a past or likely bug did, runs the one test that must catch it,
and restores the file whatever happens. A plant passes when that test is
reported FAILED; a test that passes, or a build that breaks before the test
runs, fails the plant (a compile error proves nothing about the guard).

Usage: plant_check.py [NAME ...]    (no NAME: every plant)
`PLANT_CARGO` is the cargo command, split as a shell would (default
`cargo`). Run from anywhere; paths are from the repository root. Slow: each
plant rebuilds what it touched. The full gate runs it (ci.yml, slow tier).
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Plant:
    name: str
    # (file from the root, text that must occur exactly once, its replacement)
    edits: list[tuple[str, str, str]]
    # Where to run cargo, from the root, and its `test` arguments.
    cwd: str
    args: list[str]
    # The test that must be reported FAILED.
    test: str
    why: str = field(default="")


MATRIX = ["test", "--locked", "--test", "export_matrix", "--", "--exact"]

PLANTS = [
    Plant(
        name="trace-past-a-withheld-hop",
        why="G9: the trace walks past a withheld hop to what is behind it",
        edits=[
            (
                "src/export/cloud/trace.rs",
                "            Some(input) => match judge.admit_hash(&input)? {\n"
                "                Some(open) => current = open,\n"
                "                None => break,\n"
                "            },",
                "            Some(input) => match judge.admit_hash(&input)? {\n"
                "                Some(open) => current = open,\n"
                "                None => match db\n"
                "                    .inputs_for_output(&input)\n"
                "                    .map_err(refused)?\n"
                "                    .into_iter()\n"
                "                    .find_map(|i| judge.admit_hash(&i).ok().flatten())\n"
                "                {\n"
                "                    Some(open) => current = open,\n"
                "                    None => break,\n"
                "                },\n"
                "            },",
            )
        ],
        cwd="crates/blut-web",
        args=MATRIX + ["every_surface_answers_a_and_b_as_open_only_world_o"],
        test="every_surface_answers_a_and_b_as_open_only_world_o",
    ),
    Plant(
        name="cost-filter-dropped",
        why="G10: a cost row is admitted for its tenant alone, not its job",
        edits=[
            (
                "crates/blut-web/src/lib.rs",
                "            Subject::Tenant(&self.0.tenant),\n"
                "            Subject::Job(&self.0.run_id),\n",
                "            Subject::Tenant(&self.0.tenant),\n",
            )
        ],
        cwd="crates/blut-web",
        args=MATRIX + ["every_surface_answers_a_and_b_as_open_only_world_o"],
        test="every_surface_answers_a_and_b_as_open_only_world_o",
    ),
    Plant(
        name="partial-flag",
        why="G11: the job list says it is partial when a job is withheld",
        edits=[
            (
                "crates/blut-web/src/lib.rs",
                "struct JobList {\n    jobs: Vec<JobEntry>,\n}",
                "struct JobList {\n    jobs: Vec<JobEntry>,\n"
                "    #[serde(skip_serializing_if = \"Option::is_none\")]\n"
                "    partial: Option<Word>,\n}",
            ),
            (
                "crates/blut-web/src/lib.rs",
                "        Ok(CloudResponse::json(&JobList { jobs }))",
                "        #[allow(clippy::disallowed_methods)]\n"
                "        let all = blut::jobs::list_jobs()?.len();\n"
                "        let jobs: Vec<JobEntry> = jobs;\n"
                "        let partial = (all > jobs.len()).then(|| blut_types::word!(\"partial\"));\n"
                "        Ok(CloudResponse::json(&JobList { jobs, partial }))",
            ),
        ],
        cwd="crates/blut-web",
        args=MATRIX + ["every_surface_answers_a_and_b_as_open_only_world_o"],
        test="every_surface_answers_a_and_b_as_open_only_world_o",
    ),
    Plant(
        name="cloud-builder-calls-a-local-walker",
        why="a cloud builder reads the unfiltered upstream graph",
        edits=[
            (
                "src/export/cloud/graph.rs",
                "pub fn build<J: Judge>(judge: &J, q: &str) -> Result<Found<Graph>> {\n",
                "pub fn build<J: Judge>(judge: &J, q: &str) -> Result<Found<Graph>> {\n"
                "    let _ = judge\n"
                "        .lineage()\n"
                "        .graph_upstream(crate::lineage_db::LocalOnly::box_owner(), q);\n",
            )
        ],
        cwd="crates/blut-web",
        args=MATRIX + ["export_code_never_bypasses_the_boundary"],
        test="export_code_never_bypasses_the_boundary",
    ),
    Plant(
        name="token-asks-for-a-hash-prefix",
        why="G9, G11: a short hex token is withheld where a hash the stores hold begins with it",
        edits=[
            (
                "src/export/cloud/args.rs",
                "        Ok(db.get_run(text).map_err(refused)?.is_some() || self.judge.job_dir(text).is_some())\n",
                "        let lower = text.to_lowercase();\n"
                "        let hex = !lower.is_empty() && lower.bytes().all(|b| b.is_ascii_hexdigit());\n"
                "        Ok(db.get_run(text).map_err(refused)?.is_some()\n"
                "            || self.judge.job_dir(text).is_some()\n"
                "            || (hex && !db.hashes_known_with_prefix(&lower).map_err(refused)?.is_empty()))\n",
            )
        ],
        cwd=".",
        args=[
            "test",
            "--locked",
            "--test",
            "export_property",
            "--",
            "--exact",
            "a_short_hex_token_answers_alike_whatever_restricted_data_it_begins",
        ],
        test="a_short_hex_token_answers_alike_whatever_restricted_data_it_begins",
    ),
    Plant(
        name="token-asks-for-a-hash-prefix-in-the-matrix",
        why="G9: a short hex token is withheld where a hash the stores hold begins with it (matrix)",
        edits=[
            (
                "src/export/cloud/args.rs",
                "        Ok(db.get_run(text).map_err(refused)?.is_some() || self.judge.job_dir(text).is_some())\n",
                "        let lower = text.to_lowercase();\n"
                "        let hex = !lower.is_empty() && lower.bytes().all(|b| b.is_ascii_hexdigit());\n"
                "        Ok(db.get_run(text).map_err(refused)?.is_some()\n"
                "            || self.judge.job_dir(text).is_some()\n"
                "            || (hex && !db.hashes_known_with_prefix(&lower).map_err(refused)?.is_empty()))\n",
            )
        ],
        cwd="crates/blut-web",
        args=MATRIX + ["every_surface_answers_a_and_b_as_open_only_world_o"],
        test="every_surface_answers_a_and_b_as_open_only_world_o",
    ),
    Plant(
        name="diff-input-placeholder",
        why="G9: the run diff shows a withheld input as a placeholder, and an edge's input whose output is withheld",
        edits=[
            (
                "src/export/cloud/diff.rs",
                "        if judge.admit_hash(&output)?.is_none() {\n            continue;\n        }\n",
                "        let _ = output;\n",
            )
        ],
        cwd="crates/blut-web",
        args=MATRIX + ["the_run_diff_answers_a_and_b_as_world_o"],
        test="the_run_diff_answers_a_and_b_as_world_o",
    ),
    Plant(
        name="local-walker-inside-a-macro",
        why="G13: a cloud builder calls a local walker inside a macro",
        edits=[
            (
                "src/export/cloud/graph.rs",
                "pub fn build<J: Judge>(judge: &J, q: &str) -> Result<Found<Graph>> {\n",
                "pub fn build<J: Judge>(judge: &J, q: &str) -> Result<Found<Graph>> {\n"
                "    let _ = vec![judge\n"
                "        .lineage()\n"
                "        .graph_upstream(crate::lineage_db::LocalOnly::box_owner(), q)];\n",
            )
        ],
        cwd="crates/blut-web",
        args=MATRIX + ["export_code_never_bypasses_the_boundary"],
        test="export_code_never_bypasses_the_boundary",
    ),
    Plant(
        name="route-outside-the-table",
        why="a route registered beside the table, not in it",
        edits=[
            (
                "crates/blut-web/src/lib.rs",
                "pub(crate) async fn jobs(State(state): State<AppState>) -> Response {",
                "pub(crate) fn planted() -> axum::Router<AppState> {\n"
                "    axum::Router::new().route(\"/api/planted\", axum::routing::get(jobs))\n"
                "}\n\n"
                "pub(crate) async fn jobs(State(state): State<AppState>) -> Response {",
            )
        ],
        cwd="crates/blut-web",
        args=MATRIX + ["every_web_route_is_classified"],
        test="every_web_route_is_classified",
    ),
    Plant(
        name="require-open-dropped",
        why="the web hands a launch to the CLI without --require-open",
        edits=[
            (
                "crates/blut-web/src/lib.rs",
                "        .arg(args.to_string())\n        .arg(REQUIRE_OPEN)\n",
                "        .arg(args.to_string())\n",
            )
        ],
        cwd="crates/blut-web",
        args=[
            "test",
            "--locked",
            "--test",
            "gui_run",
            "--",
            "--exact",
            "post_jobs_passes_require_open_and_maps_the_refusal_to_403",
        ],
        test="post_jobs_passes_require_open_and_maps_the_refusal_to_403",
    ),
    Plant(
        name="plan-run-require-open-dropped",
        why="the GUI hands a plan run to the CLI without --require-open",
        edits=[
            (
                "crates/blut-web/src/gui/run/mod.rs",
                "    args.push(crate::REQUIRE_OPEN.into());\n    args\n",
                "    args\n",
            )
        ],
        cwd="crates/blut-web",
        args=MATRIX
        + ["every_launch_surface_refuses_every_form_and_an_unknown_reference"],
        test="every_launch_surface_refuses_every_form_and_an_unknown_reference",
    ),
    Plant(
        name="require-open-dropped-in-the-matrix",
        why="the web hands a launch to the CLI without --require-open (matrix)",
        edits=[
            (
                "crates/blut-web/src/lib.rs",
                "        .arg(args.to_string())\n        .arg(REQUIRE_OPEN)\n",
                "        .arg(args.to_string())\n",
            )
        ],
        cwd="crates/blut-web",
        args=MATRIX
        + ["every_launch_surface_refuses_every_form_and_an_unknown_reference"],
        test="every_launch_surface_refuses_every_form_and_an_unknown_reference",
    ),
    Plant(
        name="node-start-gate-removed",
        why="a node starts without being judged, at its start or before an attempt",
        edits=[
            (
                "src/framework/executor/run_node.rs",
                "fn gate_node(task: &NodeTask, env: &NodeEnv) -> Result<Option<[u8; 32]>, NodeFailure> {\n"
                "    let Some(run) = env.custody.run() else {",
                "fn gate_node(task: &NodeTask, env: &NodeEnv) -> Result<Option<[u8; 32]>, NodeFailure> {\n"
                "    let Some(run) = env.custody.run().filter(|_| false) else {",
            )
        ],
        cwd=".",
        args=[
            "test",
            "--locked",
            "--lib",
            "-p",
            "blut",
            "--",
            "--exact",
            "framework::executor::tests::custody::the_executor_gates_each_node_as_it_starts",
        ],
        test="framework::executor::tests::custody::the_executor_gates_each_node_as_it_starts",
    ),
    Plant(
        name="spawn-gate-removed",
        why="a sub-plan a policy spawns is injected without being judged",
        edits=[
            (
                "src/framework/executor/spawn.rs",
                "    if let Some(run) = env.custody.run() {\n        run.admit_spawn(&subplan)",
                "    if let Some(run) = env.custody.run().filter(|_| false) {\n        run.admit_spawn(&subplan)",
            )
        ],
        cwd=".",
        args=[
            "test",
            "--locked",
            "--lib",
            "-p",
            "blut",
            "--",
            "--exact",
            "framework::executor::tests::custody::the_executor_admits_each_spawned_subplan",
        ],
        test="framework::executor::tests::custody::the_executor_admits_each_spawned_subplan",
    ),
]


def apply(edits: list[tuple[str, str, str]]) -> dict[Path, str]:
    """Apply `edits`; the original text of each file touched."""
    originals: dict[Path, str] = {}
    for rel, old, new in edits:
        path = ROOT / rel
        text = originals.get(path) or path.read_text(encoding="utf-8")
        originals.setdefault(path, text)
        current = path.read_text(encoding="utf-8")
        count = current.count(old)
        if count != 1:
            raise SystemExit(f"plant_check: {rel}: the planted text occurs {count} times, not once")
        path.write_text(current.replace(old, new), encoding="utf-8")
    return originals


def run(plant: Plant) -> tuple[bool, str]:
    """Plant it, run its test, restore: whether the test failed, and why."""
    cargo = shlex.split(os.environ.get("PLANT_CARGO", "cargo"))
    originals = apply(plant.edits)
    try:
        done = subprocess.run(
            cargo + plant.args,
            cwd=ROOT / plant.cwd,
            capture_output=True,
            text=True,
            timeout=3000,
        )
    finally:
        for path, text in originals.items():
            path.write_text(text, encoding="utf-8")
    out = done.stdout + done.stderr
    if f"test {plant.test} ... FAILED" in out:
        return True, "caught"
    if f"test {plant.test} ... ok" in out:
        return False, "the test passed with the plant in"
    tail = "\n".join(out.strip().splitlines()[-15:])
    return False, f"the test did not run (exit {done.returncode}):\n{tail}"


def main(names: list[str]) -> int:
    known = {p.name for p in PLANTS}
    unknown = [n for n in names if n not in known]
    if unknown:
        print(f"plant_check: no plant {', '.join(unknown)}; plants: {', '.join(sorted(known))}")
        return 2
    chosen = [p for p in PLANTS if not names or p.name in names]
    failed = 0
    for plant in chosen:
        caught, why = run(plant)
        print(f"{'caught' if caught else 'MISSED'}  {plant.name}  ({plant.why}): {why}", flush=True)
        failed += not caught
    print(f"plant_check: {len(chosen) - failed} of {len(chosen)} plants caught")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
