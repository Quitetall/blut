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


def failure_log(
    findings: list[tuple[str, str]], crate: str = "blut", baseline: str = BASELINE
) -> str:
    """A failed cargo-semver-checks run of `crate` against `baseline`
    reporting `findings`, each a (lint, "Failed in" line) pair, the line as
    the lint's template prints it."""
    lines = [
        f"     Parsing {crate} v0.5.0-alpha.1 (current)",
        f"     Parsing {crate} v{baseline} (baseline)",
        f"    Checking {crate} v{baseline} -> v0.5.0-alpha.1 (minor change)",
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
    findings: list[tuple[str, str]],
    exemptions: Path = EXEMPTIONS,
    crate: str = "blut",
    baseline: str = BASELINE,
) -> subprocess.CompletedProcess[str]:
    """Run the checker for `crate` at `baseline` on a log of `findings`."""
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "semver.log"
        log.write_text(failure_log(findings, crate, baseline), encoding="utf-8")
        return subprocess.run(
            [sys.executable, str(CHECKER), crate, baseline, str(log), str(exemptions)],
            capture_output=True,
            text=True,
            timeout=60,
        )


# The `blut` breaks CHANGELOG.md records under Unreleased that
# cargo-semver-checks reports against 0.4.0-alpha.1 and the exemptions
# record. Parameter type changes at the same count
# (LineageDb::graph_upstream, model_card, catalog::project) are not findings.
UNRELEASED_BREAKS = [
    ("enum_variant_added", "variant Action:PlanEdit in /src/blut/src/rbac.rs:40"),
    ("enum_variant_added", "variant Action:HostPresence in /src/blut/src/rbac.rs:72"),
    (
        "method_parameter_count_changed",
        "blut::lineage_db::LineageDb::trace takes 1 parameters in /src/blut/src/lineage_db.rs:1454, "
        "but now takes 2 parameters in /src/blut/src/lineage_db/graph.rs:36",
    ),
    (
        "method_parameter_count_changed",
        "blut::lineage_db::LineageDb::run_diff takes 2 parameters in /src/blut/src/lineage_db.rs:1691, "
        "but now takes 3 parameters in /src/blut/src/lineage_db/diff.rs:15",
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
    ("blut-web", "every `/api/exp` route answer `503 export refused` to every request"),
    ("blut-web", "a CLI that was not found when blut-web started is still named"),
]

# What a Breaking entry once claimed and the code does not do: the run diff
# answers `503 export refused` where the boundary refuses, a GUI launcher
# names a CLI it could not find, and the lineage views answer no 404.
UNRELEASED_BEHAVIOUR_MISSTATEMENTS = [
    ("blut-web", "`unknown run` for every refusal"),
    ("blut-web", "a fixed 502 text without the CLI's path"),
    # The lineage and experiment routes refuse every request until their
    # typed forms are served (crates/blut-web/src/lib.rs `lineage_view`,
    # exp.rs `api`): no answer of theirs is a 404.
    ("blut-web", "`404 unknown run`"),
    ("blut-web", "the lineage card `unknown artifact`"),
]


# The newest release of blut, blut-types and blut-notify, which the gate
# compares against (scripts/semver_checks.sh).
RELEASE = BASELINE

# Every finding of cargo-semver-checks 0.50.0's lints the published API of
# blut, blut-types and blut-notify shows against RELEASE, each as its lint's
# template prints it, and what CHANGELOG.md's Breaking section names it by.
# Measured on the rustdoc JSON of the release tags (blut-v0.4.0-alpha.1,
# blut-types-v0.4.0-alpha.1) and of this tree, blut with p2p, cloud and
# raft: a change to the published API adds its finding here, a row to
# scripts/semver_exemptions.tsv and a Breaking entry, or this test fails.
# Parameter type changes at the same count (`graph_upstream`, `model_card`,
# `upstream_licences` taking `LocalOnly`) are no lint's finding.
PUBLIC_CHANGES = [
    (
        "blut",
        "method_parameter_count_changed",
        "blut::lineage_db::LineageDb::trace takes 1 parameters in /src/blut/src/lineage_db.rs:1454, "
        "but now takes 2 parameters in /src/blut/src/lineage_db/graph.rs:36",
        "`LineageDb::trace(local",
    ),
    (
        "blut",
        "method_parameter_count_changed",
        "blut::lineage_db::LineageDb::run_diff takes 2 parameters in /src/blut/src/lineage_db.rs:1691, "
        "but now takes 3 parameters in /src/blut/src/lineage_db/diff.rs:15",
        "`run_diff(local, a, b)`",
    ),
    (
        "blut",
        "constructible_struct_adds_field",
        "field ArtifactMetadata.files in /src/blut/src/framework/artifact.rs:700",
        "`ArtifactMetadata` gains `files`",
    ),
    (
        "blut",
        "constructible_struct_adds_field",
        "field CacheHit.files in /src/blut/src/framework/cache.rs:680",
        "`framework::CacheHit` gains `files`",
    ),
    (
        "blut",
        "constructible_struct_adds_field",
        "field CacheRecord.writer in /src/blut/src/framework/cache.rs:110",
        "`CacheRecord` gains `writer`",
    ),
    (
        "blut",
        "enum_variant_added",
        "variant TrainError:NotOpen in /src/blut/src/error.rs:38",
        "`TrainError` gains `NotOpen`",
    ),
    (
        "blut",
        "enum_variant_added",
        "variant StageError:Preempted in /src/blut/src/framework/stage.rs:40",
        "`StageError::Preempted { detail }`",
    ),
    (
        "blut",
        "enum_variant_added",
        "variant Outcome:Preempted in /src/blut/src/run_ledger.rs:60",
        "`run_ledger::Outcome::Preempted`",
    ),
    (
        "blut",
        "enum_variant_added",
        "variant Action:PlanEdit in /src/blut/src/rbac.rs:40",
        "`rbac::Action` gains `PlanEdit`",
    ),
    # The Computer page's changes (yellow's GPU-WEB): recorded from the
    # exemptions row and the code, not re-measured from rustdoc JSON.
    (
        "blut",
        "enum_variant_added",
        "variant Action:HostPresence in /src/blut/src/rbac.rs:72",
        "`rbac::Action` gains `HostPresence`",
    ),
    (
        "blut",
        "enum_variant_added",
        "variant MeshFrame:AdvertGossip in /src/blut/src/p2p/mesh_wire.rs:120",
        "`MeshFrame` gains `AdvertGossip`",
    ),
    (
        "blut",
        "enum_variant_added",
        "variant MeshFrame:KeyRotation in /src/blut/src/p2p/mesh_wire.rs:125",
        "`KeyRotation`",
    ),
    (
        "blut",
        "constructible_struct_adds_field",
        "field StatusRow.indirect in /src/blut/src/p2p/cluster.rs:300",
        "`StatusRow` gains `indirect`, `via` and `age_secs`",
    ),
    (
        "blut",
        "constructible_struct_adds_field",
        "field StatusRow.via in /src/blut/src/p2p/cluster.rs:302",
        "`StatusRow` gains `indirect`, `via` and `age_secs`",
    ),
    (
        "blut",
        "constructible_struct_adds_field",
        "field StatusRow.age_secs in /src/blut/src/p2p/cluster.rs:304",
        "`StatusRow` gains `indirect`, `via` and `age_secs`",
    ),
    (
        "blut",
        "function_parameter_count_changed",
        "blut::p2p::cluster::status now takes 7 parameters instead of 6, in /src/blut/src/p2p/cluster.rs:400",
        "`p2p::cluster::status` takes a key check",
    ),
    (
        "blut-types",
        "constructible_struct_adds_field",
        "field SlaBreach.admitted in /src/blut-types/src/sla.rs:72",
        "`SlaBreach` gains `admitted`",
    ),
    (
        "blut-notify",
        "enum_variant_missing",
        "variant NotifyError::RestrictedOutbound, previously in file /src/blut-notify/src/lib.rs:48",
        "`NotifyError::RestrictedOutbound`",
    ),
    (
        "blut-notify",
        "enum_variant_added",
        "variant NotifyError:Held in /src/blut-notify/src/lib.rs:168",
        "`NotifyError::Held`",
    ),
    (
        "blut-notify",
        "function_missing",
        "function blut_notify::breach_to_envelope, previously in file /src/blut-notify/src/lib.rs:101",
        "`breach_to_envelope` is removed",
    ),
    (
        "blut-notify",
        "function_parameter_count_changed",
        "blut_notify::notify_breaches now takes 4 parameters instead of 2, in /src/blut-notify/src/lib.rs:246",
        "`notify_breaches(sink, breaches, jobs_dir, custodian)`",
    ),
    # Found by CI at the 0.4.0-alpha.2 candidate (run 53209446495), as its
    # cargo-semver-checks 0.50.0 printed them; files and lines are CI's.
    (
        "blut",
        "constructible_struct_adds_field",
        "field ExecutionRequest.leave_check in /src/blut/src/framework/execution.rs:217",
        "`ExecutionRequest` gains `leave_check`",
    ),
    (
        "blut",
        "auto_trait_impl_removed",
        "type ExecutionRequest is no longer UnwindSafe, in /src/blut/src/framework/execution.rs:185",
        "no longer `UnwindSafe` or `RefUnwindSafe`",
    ),
    (
        "blut",
        "auto_trait_impl_removed",
        "type ExecutionRequest is no longer RefUnwindSafe, in /src/blut/src/framework/execution.rs:185",
        "no longer `UnwindSafe` or `RefUnwindSafe`",
    ),
    (
        "blut",
        "function_parameter_count_changed",
        "blut::p2p::mesh_runner::dispatch_stage now takes 13 parameters instead of 12, in /src/blut/src/p2p/mesh_runner.rs:541",
        "`p2p::mesh_runner::dispatch_stage` takes a `LeaveCheck`",
    ),
    (
        "blut",
        "function_parameter_count_changed",
        "blut::p2p::dispatch_stage now takes 13 parameters instead of 12, in /src/blut/src/p2p/mesh_runner.rs:541",
        "(also `p2p::dispatch_stage`)",
    ),
    (
        "blut",
        "constructible_struct_adds_field",
        "field CacheRecord.seal in /src/blut/src/framework/cache.rs:115",
        "`CacheRecord` gains `writer` and `seal`",
    ),
    (
        "blut",
        "constructible_struct_adds_private_field",
        "field CacheHandle.custody in /src/blut/src/framework/cache.rs:218",
        "`framework::CacheHandle` gains a private `custody`",
    ),
    (
        "blut",
        "constructible_struct_adds_field",
        "field MetricRow.restricted in /src/blut/src/lineage_db/rows.rs:134",
        "`lineage_db::MetricRow` gain `restricted`",
    ),
    (
        "blut",
        "enum_struct_variant_field_added",
        "field profile of variant StageEvent::StageAdmitted in /src/blut/src/framework/status.rs:203",
        "`StageEvent::StageAdmitted` and `StageEvent::StagePlaced` gain a `profile` field",
    ),
    (
        "blut",
        "enum_struct_variant_field_added",
        "field profile of variant StageEvent::StagePlaced in /src/blut/src/framework/status.rs:242",
        "`StageEvent::StageAdmitted` and `StageEvent::StagePlaced` gain a `profile` field",
    ),
    (
        "blut",
        "method_parameter_count_changed",
        "blut::broker::tenant_quota::TenantAdmission::executor_budget_gib takes 1 parameters in "
        "/src/blut/src/broker/tenant_quota.rs:69, but now takes 0 parameters in "
        "/src/blut/src/broker/tenant_quota.rs:98",
        "`TenantAdmission::executor_budget_gib()` and `TenantAdmission::reserve(fp)` lose their `floor_gib` argument",
    ),
    (
        "blut",
        "method_parameter_count_changed",
        "blut::broker::tenant_quota::TenantAdmission::reserve takes 2 parameters in "
        "/src/blut/src/broker/tenant_quota.rs:97, but now takes 1 parameters in "
        "/src/blut/src/broker/tenant_quota.rs:124",
        "`TenantAdmission::executor_budget_gib()` and `TenantAdmission::reserve(fp)` lose their `floor_gib` argument",
    ),
    (
        "blut",
        "function_missing",
        "function blut::broker::tenant_quota::live_headroom_hold, previously in file "
        "/src/blut/src/broker/tenant_quota.rs:116",
        "`live_headroom_hold` and `wait_for_live_headroom` are removed",
    ),
    (
        "blut",
        "function_missing",
        "function blut::broker::tenant_quota::wait_for_live_headroom, previously in file "
        "/src/blut/src/broker/tenant_quota.rs:153",
        "`live_headroom_hold` and `wait_for_live_headroom` are removed",
    ),
    (
        "blut",
        "inherent_method_missing",
        "MeshNode::forward_status, previously in file /src/blut/src/p2p/node.rs:694",
        "`p2p::MeshNode::forward_status` is removed",
    ),
    *(
        (
            "blut",
            "enum_no_repr_variant_discriminant_changed",
            f"variant Action::{variant} {was} -> {now} in /src/blut/src/rbac.rs:{line}",
            "cast (`as`) to numbers two higher",
        )
        for variant, was, now, line in [
            ("PlanPromote", 5, 7, 74),
            ("PlanRollback", 6, 8, 75),
            ("SecretSet", 7, 9, 76),
            ("TokenAdmin", 8, 10, 77),
            ("TenantAdmin", 9, 11, 78),
        ]
    ),
    (
        "blut-types",
        "enum_no_repr_variant_discriminant_changed",
        "variant Determinism::Nondeterministic 1 -> 2 in /src/blut-types/src/semantics.rs:40",
        "`Determinism::Nondeterministic` 1 → 2",
    ),
    (
        "blut-types",
        "enum_no_repr_variant_discriminant_changed",
        "variant EstimateBasis::Calibrated 1 -> 3 in /src/blut-types/src/history.rs:227",
        "`EstimateBasis::Calibrated` 1 → 3",
    ),
    (
        "blut-types",
        "enum_no_repr_variant_discriminant_changed",
        "variant EstimateBasis::AllNodes 2 -> 4 in /src/blut-types/src/history.rs:230",
        "`EstimateBasis::AllNodes` 2 → 4",
    ),
    *(
        (
            "blut-types",
            "enum_tuple_variant_changed_kind",
            f"variant TrainerLine::{variant} in /src/blut-types/src/track.rs:{line}",
            "`TrainerLine::Params`, `Summary` and `Identity` are struct variants",
        )
        for variant, line in [("Params", 582), ("Summary", 591), ("Identity", 598)]
    ),
]

# blut-graph-core is not published in 0.4.0-alpha.2 (owner decision
# 2027-01-01): the gate compares its source against 0.3.0, crates.io's
# newest, and CHANGELOG.md's Unreleased Breaking entry names its breaks.
GRAPH_CORE_BASELINE = "0.3.0"
GRAPH_CORE_CHANGES = [
    (
        "blut-graph-core",
        "constructible_struct_adds_field",
        f"field CompileLimits.{field} in /src/blut-graph-core/src/compile/compiler.rs:{line}",
        "`CompileLimits` gains `max_region_states`, `max_contract_labels` and `max_contract_bytes`",
    )
    for field, line in [
        ("max_region_states", 72),
        ("max_contract_labels", 78),
        ("max_contract_bytes", 81),
    ]
] + [
    (
        "blut-graph-core",
        "enum_variant_added",
        "variant CompileError:InvocationContractMismatch in /src/blut-graph-core/src/compile/error.rs:52",
        "`CompileError` gains `InvocationContractMismatch`",
    )
]


def recorded(baseline: str) -> set[tuple[str, str, str]]:
    """The (crate, lint, item) rows scripts/semver_exemptions.tsv keys to
    `baseline`."""
    rows = set()
    for row in EXEMPTIONS.read_text(encoding="utf-8").splitlines():
        if row.startswith("#") or not row.strip():
            continue
        crate, at, lint, item = row.split("\t")
        if at == baseline:
            rows.add((crate, lint, item))
    return rows


def exempted(result: subprocess.CompletedProcess[str], crate: str) -> set[tuple[str, str, str]]:
    """The (crate, lint, item) findings the checker read and exempted."""
    out = set()
    prefix = f"semver_exempt: {crate} "
    for line in result.stdout.splitlines():
        if line.startswith(prefix) and line.endswith(": exempt"):
            lint, item = line[len(prefix) : -len(": exempt")].split(": ", 1)
            out.add((crate, lint, item))
    return out


def unreleased_breaking() -> list[str]:
    """The Breaking entries CHANGELOG.md records since BASELINE, each with
    its whitespace collapsed: those of Unreleased and of every release cut
    after BASELINE, which the gate still compares against until it moves."""
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    heading = f"\n## [{BASELINE}]"
    if heading not in text:
        raise AssertionError(f"CHANGELOG.md has no {heading.strip()} section")
    since = text.split("\n## [Unreleased]", 1)[1].split(heading, 1)[0]
    entries = []
    for section in since.split("\n## ["):
        if "\n### Breaking\n" not in section:
            continue
        breaking = section.split("\n### Breaking\n", 1)[1].split("\n### ", 1)[0]
        # The section's text begins with its first entry's "- ".
        entries += [" ".join(entry.split()) for entry in ("\n" + breaking).split("\n- ")[1:]]
    if not entries:
        raise AssertionError(f"CHANGELOG.md records no Breaking entry since {BASELINE}")
    return entries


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

    def test_changelog_and_semver_records_cover_every_public_change(self) -> None:
        """G21: every public change since the release is a recorded
        exemption and a Breaking entry, and every row keyed to the release
        is one of them, so neither a break nor a stale row hides."""
        entries = unreleased_breaking()
        read: set[tuple[str, str, str]] = set()
        for crate, baseline, changes in (
            ("blut", RELEASE, PUBLIC_CHANGES),
            ("blut-types", RELEASE, PUBLIC_CHANGES),
            ("blut-notify", RELEASE, PUBLIC_CHANGES),
            ("blut-graph-core", GRAPH_CORE_BASELINE, GRAPH_CORE_CHANGES),
        ):
            findings = [(lint, line) for c, lint, line, _ in changes if c == crate]
            with self.subTest(crate=crate):
                result = check(findings, crate=crate, baseline=baseline)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertNotIn("NOT EXEMPT", result.stdout)
                found = exempted(result, crate)
                self.assertEqual(len(found), len(findings), result.stdout)
                read |= found
        self.assertEqual(recorded(RELEASE) - read, set(), "rows of no public change")
        self.assertEqual(recorded(GRAPH_CORE_BASELINE) - read, set(), "rows of no public change")
        for crate, lint, line, named in PUBLIC_CHANGES + GRAPH_CORE_CHANGES:
            with self.subTest(finding=line):
                self.assertTrue(
                    any(named in entry for entry in entries),
                    f"no Breaking entry names {named} ({crate} {lint})",
                )
        # A change with no row fails the gate; one that no entry names, this test.
        planted = (
            "enum_variant_added",
            "variant NotifyError:Planted in /src/blut-notify/src/lib.rs:170",
        )
        findings = [(lint, line) for c, lint, line, _ in PUBLIC_CHANGES if c == "blut-notify"]
        result = check(findings + [planted], crate="blut-notify", baseline=RELEASE)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("variant NotifyError:Planted: NOT EXEMPT", result.stdout)
        self.assertFalse(any("`NotifyError::Planted`" in entry for entry in entries))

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
        finding = [
            (
                "function_parameter_count_changed",
                "blut::catalog::project now takes 3 parameters instead of 2, in /src/blut/src/catalog.rs:77",
            )
        ]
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
