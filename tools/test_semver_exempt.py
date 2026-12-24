#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the published-API gate's exemptions: scripts/semver_exempt.py and
scripts/semver_exemptions.tsv.

cargo-semver-checks runs only in the slow tier (scripts/semver_checks.sh), so a
break that CHANGELOG.md records but the exemptions do not surfaced only when a
release was tagged. These tests feed the checker logs in cargo-semver-checks'
own output format, with each lint's item as its template prints it, so a
missing or misspelled row fails here, in the fast tier.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHECKER = ROOT / "scripts" / "semver_exempt.py"
EXEMPTIONS = ROOT / "scripts" / "semver_exemptions.tsv"
# The release scripts/semver_checks.sh compares `blut` against.
BASELINE = "0.4.0-alpha.1"


def failure_log(findings: list[tuple[str, str]]) -> str:
    """A failed cargo-semver-checks run reporting `findings`, each a (lint,
    "Failed in" line) pair, the line as the lint's template prints it."""
    lines = [
        "     Parsing blut v0.4.0-alpha.1 (current)",
        "     Parsing blut v0.4.0-alpha.1 (baseline)",
        "    Checking blut v0.4.0-alpha.1 -> v0.4.0-alpha.1 (minor change)",
    ]
    lints: dict[str, list[str]] = {}
    for lint, line in findings:
        lints.setdefault(lint, []).append(line)
    for lint, failed_in in lints.items():
        lines += [
            "",
            f"--- failure {lint}: a planted description ---",
            "",
            "Description:",
            "A publicly-visible item changed.",
            "        ref: https://doc.rust-lang.org/cargo/reference/semver.html",
            f"       impl: https://github.com/obi1kenobi/cargo-semver-checks/tree/v0.50.0/src/lints/{lint}.ron",
            "",
            "Failed in:",
        ]
        lines += [f"  {line}" for line in failed_in]
    lines += [
        "",
        f"     Summary semver requires new major version: {len(lints)} major and 0 minor checks failed",
    ]
    return "\n".join(lines) + "\n"


def check(
    findings: list[tuple[str, str]], exemptions: Path = EXEMPTIONS
) -> subprocess.CompletedProcess[str]:
    """Run the checker for blut at 0.4.0-alpha.1 on a log of `findings`."""
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "semver.log"
        log.write_text(failure_log(findings), encoding="utf-8")
        return subprocess.run(
            [sys.executable, str(CHECKER), "blut", BASELINE, str(log), str(exemptions)],
            capture_output=True,
            text=True,
            timeout=60,
        )


# The `blut` breaks CHANGELOG.md records under Unreleased that
# cargo-semver-checks reports against 0.4.0-alpha.1 and the exemptions
# record. Parameter type changes at the same count
# (LineageDb::graph_upstream, model_card) are not findings.
UNRELEASED_BREAKS = [
    (
        "function_parameter_count_changed",
        "blut::catalog::project now takes 3 parameters instead of 2, in /src/blut/src/catalog.rs:77",
    ),
    (
        "function_parameter_count_changed",
        "blut::catalog::build_index now takes 3 parameters instead of 2, in /src/blut/src/catalog.rs:278",
    ),
    ("enum_variant_added", "variant Action:PlanEdit in /src/blut/src/rbac.rs:40"),
    (
        "method_parameter_count_changed",
        "blut::lineage_db::LineageDb::trace now takes 3 parameters instead of 2, in /src/blut/src/lineage_db/graph.rs:63",
    ),
    (
        "method_parameter_count_changed",
        "blut::lineage_db::LineageDb::run_diff now takes 4 parameters instead of 3, in /src/blut/src/lineage_db/diff.rs:13",
    ),
    (
        "constructible_struct_adds_field",
        "field ArtifactMetadata.files in /src/blut/src/framework/artifact.rs:700",
    ),
    (
        "constructible_struct_adds_field",
        "field CacheHit.files in /src/blut/src/framework/cache.rs:680",
    ),
]

# Breaks of the unreleased cycle that change behaviour, not a signature: no
# lint reports them, so no row exempts them, and CHANGELOG.md's Unreleased
# Breaking section must name each: the item, and what changed.
UNRELEASED_BEHAVIOUR_BREAKS = [
    ("`run_ledger::exportable`", '`"   "`'),
    ("`run_ledger::exportable`", '`" lamquant"`'),
    ("blut-web", "`withheld_restricted_rows`"),
    ("blut-web", "`stdout` and `stderr`"),
    ("blut-web", "drops `log`"),
    ("blut-web", "`job is not exportable`"),
    ("blut-web", "`no card for artifact`"),
    # Every route the export boundary judges refuses alike; the export
    # matrix holds each to a 503 where the stores refuse.
    ("blut-web", "`export::surfaces::WEB_ROUTES` classifies as an export"),
    ("blut-web", "answers `503 export refused` where the stores cannot be read or judged"),
    ("blut-web", "the run diff 404 with the engine's error"),
    ("blut-web", "`404 unknown run` for a run it does not know or the boundary withholds"),
    ("blut-web", "a CLI that was not found when blut-web started is still named"),
]

# What a Breaking entry once claimed and the code does not do: the run diff
# answers `503 export refused` where the boundary refuses, and a GUI
# launcher names a CLI it could not find.
UNRELEASED_BEHAVIOUR_MISSTATEMENTS = [
    ("blut-web", "`unknown run` for every refusal"),
    ("blut-web", "a fixed 502 text without the CLI's path"),
]


def unreleased_breaking() -> list[str]:
    """The entries of CHANGELOG.md's Unreleased Breaking section, each with
    its whitespace collapsed."""
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    unreleased = text.split("\n## [Unreleased]", 1)[1].split("\n## [", 1)[0]
    breaking = unreleased.split("\n### Breaking\n", 1)[1].split("\n### ", 1)[0]
    return [" ".join(entry.split()) for entry in breaking.split("\n- ")[1:]]


class SemverExemptTest(unittest.TestCase):
    def test_no_breaking_entry_claims_what_the_code_does_not_do(self) -> None:
        entries = unreleased_breaking()
        for item, claim in UNRELEASED_BEHAVIOUR_MISSTATEMENTS:
            with self.subTest(item=item, claim=claim):
                named = [e for e in entries if e.startswith("**") and item in e.split("**")[1]]
                self.assertTrue(named, f"no Breaking entry names {item}")
                self.assertFalse(
                    any(claim in entry for entry in named),
                    f"the Breaking entry for {item} still says {claim}",
                )

    def test_the_behaviour_breaks_of_the_unreleased_cycle_are_recorded(self) -> None:
        entries = unreleased_breaking()
        for item, change in UNRELEASED_BEHAVIOUR_BREAKS:
            with self.subTest(item=item, change=change):
                named = [e for e in entries if e.startswith("**") and item in e.split("**")[1]]
                self.assertTrue(named, f"no Breaking entry names {item}")
                change = " ".join(change.split())
                self.assertTrue(
                    any(change in entry for entry in named),
                    f"the Breaking entry for {item} does not say {change}",
                )

    def test_the_recorded_breaks_of_the_unreleased_cycle_are_exempt(self) -> None:
        result = check(UNRELEASED_BREAKS)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("NOT EXEMPT", result.stdout)

    def test_an_unrecorded_break_fails_the_gate(self) -> None:
        planted = (
            "function_parameter_count_changed",
            "blut::catalog::planted now takes 2 parameters instead of 1, in /src/blut/src/catalog.rs:1",
        )
        result = check(UNRELEASED_BREAKS + [planted])
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(
            "blut::catalog::planted now takes 2 parameters instead of 1,: NOT EXEMPT",
            result.stdout,
        )

    def test_a_parameter_count_row_needs_its_trailing_comma(self) -> None:
        finding = [UNRELEASED_BREAKS[0]]
        with tempfile.TemporaryDirectory() as tmp:
            for item, code in (
                ("blut::catalog::project now takes 3 parameters instead of 2,", 0),
                ("blut::catalog::project now takes 3 parameters instead of 2", 1),
            ):
                with self.subTest(item=item):
                    tsv = Path(tmp) / "exemptions.tsv"
                    tsv.write_text(
                        f"blut\t{BASELINE}\tfunction_parameter_count_changed\t{item}\n",
                        encoding="utf-8",
                    )
                    result = check(finding, tsv)
                    self.assertEqual(result.returncode, code, result.stdout + result.stderr)

    def test_every_row_has_four_fields(self) -> None:
        for n, row in enumerate(EXEMPTIONS.read_text(encoding="utf-8").splitlines(), 1):
            if row.startswith("#") or not row.strip():
                continue
            with self.subTest(line=n):
                self.assertEqual(len(row.split("\t")), 4, row)

    def test_every_row_is_against_the_baseline_the_gate_compares(self) -> None:
        # A row against an older release never applies again: it reads as an
        # exemption and exempts nothing.
        script = (ROOT / "scripts" / "semver_checks.sh").read_text(encoding="utf-8")
        targets = re.search(r"^TARGETS=\(\n(.*?)^\)", script, re.M | re.S)
        self.assertIsNotNone(targets, "no TARGETS in scripts/semver_checks.sh")
        baselines = dict(
            re.findall(r'^\s*"([^:"]+):([^:"]+):[^"]*"\s*$', targets.group(1), re.M)
        )
        self.assertEqual(baselines.get("blut"), BASELINE)
        for n, row in enumerate(EXEMPTIONS.read_text(encoding="utf-8").splitlines(), 1):
            if row.startswith("#") or not row.strip():
                continue
            crate, baseline = row.split("\t")[:2]
            with self.subTest(line=n):
                self.assertEqual(baseline, baselines.get(crate), row)


if __name__ == "__main__":
    unittest.main()
