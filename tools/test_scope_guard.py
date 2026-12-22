#!/usr/bin/env python3
"""Tests for the two charter guards: scripts/scope_guard.sh and
tools/check_engine_deps.py (docs/EXPERIMENTS.md section 1).

Each test builds a small tree and plants one thing in it, so a guard that
stopped matching fails here rather than passing quietly on a clean src/.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHECK_ENGINE_DEPS = ROOT / "tools" / "check_engine_deps.py"


class ScopeGuardTest(unittest.TestCase):
    def guard(
        self, source: str, path: str = "src/planted.rs", allow: str = ""
    ) -> subprocess.CompletedProcess[str]:
        """Run the guard on a tree holding one source file and one allowlist."""
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp)
            (tree / "scripts").mkdir()
            shutil.copy(ROOT / "scripts" / "scope_guard.sh", tree / "scripts")
            (tree / "scripts" / "scope_guard.allow").write_text(allow)
            planted = tree / path
            planted.parent.mkdir(parents=True)
            planted.write_text(source)
            return subprocess.run(
                ["bash", "scripts/scope_guard.sh"],
                cwd=tree,
                capture_output=True,
                text=True,
                timeout=60,
            )

    def assert_refused(self, source: str, label: str) -> None:
        result = self.guard(source)
        self.assertEqual(result.returncode, 1, result)
        self.assertIn(f"SCOPE-BLOAT [{label}", result.stderr)

    def test_http_clients_are_refused(self) -> None:
        for source in (
            "use reqwest::blocking::Client;\n",
            "fn f(u: &str) -> R { let r = reqwest::blocking::get(u)?; Ok(r) }\n",
            "use ureq::Agent;\n",
            "use isahc::prelude::*;\n",
            "use attohttpc::get;\n",
            "use surf::Client;\n",
        ):
            with self.subTest(source=source):
                self.assert_refused(source, "HTTP client in engine")

    def test_http_server_is_refused(self) -> None:
        self.assert_refused("use axum::Router;\n", "HTTP/web server")

    def test_comments_and_filter_strings_pass(self) -> None:
        for source in (
            "// use reqwest\nfn f() {}\n",
            "//! `reqwest::blocking` lives in crates/blut-notify.\nfn f() {}\n",
            "fn f() {} // not reqwest::get\n",
            'const FILTER: &str = "hyper=warn,reqwest=warn";\n',
        ):
            with self.subTest(source=source):
                result = self.guard(source)
                self.assertEqual(result.returncode, 0, result)

    def test_allowlist_exempts_only_the_listed_path(self) -> None:
        source = "use reqwest::blocking::Client;\n"
        allow = "src/broker/probe.rs  # ADR 0046\n"
        listed = self.guard(source, "src/broker/probe.rs", allow)
        self.assertEqual(listed.returncode, 0, listed)
        sibling = self.guard(source, "src/broker/gpu.rs", allow)
        self.assertEqual(sibling.returncode, 1, sibling)

    def test_failure_names_the_sidecars(self) -> None:
        result = self.guard("use reqwest::blocking::Client;\n")
        self.assertIn("crates/blut-notify", result.stderr)
        self.assertNotIn("wandb", result.stderr)


class EngineDepsTest(unittest.TestCase):
    def check(self, manifest: str) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Cargo.toml"
            path.write_text(manifest)
            return subprocess.run(
                [sys.executable, str(CHECK_ENGINE_DEPS), str(path)],
                capture_output=True,
                text=True,
                timeout=60,
            )

    def test_direct_http_dependencies_are_refused(self) -> None:
        for manifest in (
            '[dependencies]\nreqwest = "0.12"\n',
            '[dependencies]\naxum = { version = "0.8", optional = true }\n',
            '[dependencies]\ntiny_http = "0.12"\n',
            '[dependencies.actix-web]\nversion = "4"\n',
            "[target.'cfg(unix)'.dependencies]\nhyper = \"1\"\n",
            '[dependencies]\nhttp = { package = "ureq", version = "3" }\n',
        ):
            with self.subTest(manifest=manifest):
                result = self.check(manifest)
                self.assertEqual(result.returncode, 1, result)
                self.assertIn("HTTP in the engine crate", result.stderr)

    def test_object_store_and_dev_dependencies_pass(self) -> None:
        for manifest in (
            '[dependencies]\nobject_store = { version = "0.14", features = ["aws"] }\n',
            '[dependencies]\nserde = "1"\n[dev-dependencies]\nreqwest = "0.12"\n',
        ):
            with self.subTest(manifest=manifest):
                result = self.check(manifest)
                self.assertEqual(result.returncode, 0, result)

    def test_unreadable_manifest_is_not_a_pass(self) -> None:
        result = self.check("[dependencies\n")
        self.assertEqual(result.returncode, 2, result)

    def check_tree(self, root: str, keystone: str) -> subprocess.CompletedProcess[str]:
        """Run the check on a tree with an engine and a blut-types manifest."""
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp)
            (tree / "Cargo.toml").write_text(root)
            (tree / "crates" / "blut-types").mkdir(parents=True)
            (tree / "crates" / "blut-types" / "Cargo.toml").write_text(keystone)
            return subprocess.run(
                [sys.executable, str(CHECK_ENGINE_DEPS), str(tree / "Cargo.toml")],
                capture_output=True,
                text=True,
                timeout=60,
            )

    def test_the_semantic_graph_crates_stay_out_of_the_engine_and_keystone(self) -> None:
        clean = '[dependencies]\nserde = "1"\n'
        planted = (
            '[dependencies]\nblut-graph-core = { path = "crates/blut-graph-core" }\n',
            '[dev-dependencies]\nblut-semantic = { path = "crates/blut-semantic" }\n',
            "[target.'cfg(unix)'.build-dependencies]\nblut_graph_core = \"0.3\"\n",
            '[dependencies]\ngc = { package = "blut-graph-core", version = "0.3" }\n',
        )
        self.assertEqual(self.check_tree(clean, clean).returncode, 0)
        for manifest in planted:
            for root, keystone in ((manifest, clean), (clean, manifest)):
                with self.subTest(root=root, keystone=keystone):
                    result = self.check_tree(root, keystone)
                    self.assertEqual(result.returncode, 1, result)
                    self.assertIn("never depend on the semantic-graph crates", result.stderr)


class HostReaderPatternsTest(unittest.TestCase):
    """S2a: the PSI, cgroup and per-process /proc readers may live only in
    allowlisted files (src/broker/probe.rs and the existing exemptions)."""

    LABEL = "host pressure/cgroup monitoring"
    guard = ScopeGuardTest.guard
    assert_refused = ScopeGuardTest.assert_refused

    def test_proc_pid_and_pressure_readers_are_refused(self) -> None:
        for source in (
            'fn f(pid: u32) { let _ = std::fs::read_to_string(format!("/proc/{pid}/status")); }\n',
            'const P: &str = "/proc/pressure/cpu";\n',
            'fn f() { let _ = std::fs::read_to_string("/proc/1/stat"); }\n',
            'fn f() { let _ = std::fs::read_to_string("/proc/self/cgroup"); }\n',
            'fn f(d: &std::path::Path) { let _ = d.join("cpu.pressure"); }\n',
        ):
            with self.subTest(source=source):
                self.assert_refused(source, self.LABEL)

    def test_the_same_lines_pass_under_an_allowlisted_path(self) -> None:
        allow = "src/broker/probe.rs  # ADR 0046\n"
        for source in (
            'fn f(pid: u32) { let _ = std::fs::read_to_string(format!("/proc/{pid}/status")); }\n',
            'const P: &str = "/proc/pressure/cpu";\n',
        ):
            with self.subTest(source=source):
                listed = self.guard(source, "src/broker/probe.rs", allow)
                self.assertEqual(listed.returncode, 0, listed)
                sibling = self.guard(source, "src/broker/rules.rs", allow)
                self.assertEqual(sibling.returncode, 1, sibling)

    def test_other_proc_paths_and_comments_pass(self) -> None:
        for source in (
            "// reads /proc/pressure/cpu\nfn f() {}\n",
            'const S: &str = "/proc/self/exe";\n',
            'const T: &str = "pressure";\n',
        ):
            with self.subTest(source=source):
                result = self.guard(source)
                self.assertEqual(result.returncode, 0, result)

    def test_the_real_tree_passes(self) -> None:
        result = subprocess.run(
            ["bash", "scripts/scope_guard.sh"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result)


if __name__ == "__main__":
    unittest.main()
