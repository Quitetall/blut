#!/usr/bin/env python3
"""Fail if the engine crate depends directly on an HTTP client or server.

The charter keeps HTTP out of the engine: servers by ADR 0034, clients by
docs/EXPERIMENTS.md section 1. Both belong in sidecar crates (crates/*, ADR
0083), which have their own manifests and are not checked here.
scripts/scope_guard.sh finds HTTP code in src/; this finds the dependency that
would make such code compile.

Checked: [dependencies] and every [target.*.dependencies] of the root
Cargo.toml, optional entries included, by the crate an entry pulls in, so
`http = { package = "reqwest" }` is found too. Not checked: dev- and
build-dependencies, which are not linked into the engine, and transitive
dependencies.

It also fails when a Unix-only crate (UNIX_ONLY: `nix`) is a dependency of
any target in the root Cargo.toml or a crates/*/Cargo.toml: it belongs under
[target.'cfg(unix)'.dependencies], so a Windows build does not pull it in.

And it fails when the engine or the wasm32 keystone (crates/blut-types)
names the semantic-graph compiler or its adapter (SEMANTIC_GRAPH) in any
dependency table, dev and build included: blut-semantic depends inward on
the engine and blut-types, never the reverse (ROADMAP.md, "Semantic graphs
on the executor").

Usage: check_engine_deps.py [CARGO_TOML]
Exit: 0 clean, 1 a forbidden dependency, 2 the manifest cannot be read.
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

FORBIDDEN = {
    # clients
    "reqwest", "ureq", "isahc", "attohttpc", "surf",
    # servers, and the library under most of both
    "hyper", "axum", "warp", "actix-web", "rocket", "tiny-http",
}  # fmt: skip

# The one sanctioned way HTTP reaches the engine. object_store is the cloud
# queue's blob store (ADR 0082); the `s3` feature turns on its `aws` feature,
# which pulls in an HTTP client transitively. The engine itself never names
# that client (docs/EXPERIMENTS.md section 1).
SANCTIONED = {"object_store": "ADR 0082, docs/EXPERIMENTS.md section 1"}

# Crates that only build for Unix. Each must sit under a `cfg(unix)` target
# table, never in [dependencies] or a table another platform also reads.
UNIX_ONLY = {"nix"}
UNIX_TABLE = "target.'cfg(unix)'.dependencies"

# The semantic-graph compiler and its adapter. Neither may appear in the
# engine's or the keystone's manifest: the arrow points from blut-semantic in.
SEMANTIC_GRAPH = {"blut-graph-core", "blut-semantic"}
KEYSTONE = Path("crates/blut-types/Cargo.toml")


def direct_dependencies(manifest: dict) -> list[tuple[str, str]]:
    """(table, crate) for each normal dependency, renames resolved."""
    tables = {"dependencies": manifest.get("dependencies", {})}
    for target, table in manifest.get("target", {}).items():
        tables[f"target.'{target}'.dependencies"] = table.get("dependencies", {})
    return [
        (table, spec.get("package", key) if isinstance(spec, dict) else key)
        for table, entries in tables.items()
        for key, spec in entries.items()
    ]


def every_dependency(manifest: dict) -> list[tuple[str, str]]:
    """(table, crate) for each normal, dev and build dependency of every
    target, renames resolved."""
    kinds = ("dependencies", "dev-dependencies", "build-dependencies")
    tables = {kind: manifest.get(kind, {}) for kind in kinds}
    for target, table in manifest.get("target", {}).items():
        for kind in kinds:
            tables[f"target.'{target}'.{kind}"] = table.get(kind, {})
    return [
        (table, spec.get("package", key) if isinstance(spec, dict) else key)
        for table, entries in tables.items()
        for key, spec in entries.items()
    ]


def semantic_graph_inward(path: Path, manifest: dict) -> list[str]:
    """One line per dependency on the semantic-graph crates."""
    return [
        f"{path}: [{table}] {crate}: the engine and blut-types never depend "
        "on the semantic-graph crates"
        for table, crate in every_dependency(manifest)
        if crate.replace("_", "-") in SEMANTIC_GRAPH
    ]


def unix_only_misplaced(path: Path, manifest: dict) -> list[str]:
    """One line per Unix-only crate outside a `cfg(unix)` table."""
    return [
        f"{path}: [{table}] {crate}: Unix-only, move it to [{UNIX_TABLE}]"
        for table, crate in direct_dependencies(manifest)
        if crate in UNIX_ONLY and table != UNIX_TABLE
    ]


def main(argv: list[str]) -> int:
    default = Path(__file__).resolve().parent.parent / "Cargo.toml"
    path = Path(argv[1]) if len(argv) > 1 else default
    try:
        manifest = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        print(f"check_engine_deps: cannot read {path}: {error}", file=sys.stderr)
        return 2

    misplaced = unix_only_misplaced(path, manifest)
    sidecars = sorted(path.parent.glob("crates/*/Cargo.toml"))
    for sidecar in sidecars:
        try:
            sidecar_manifest = tomllib.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            print(f"check_engine_deps: cannot read {sidecar}: {error}", file=sys.stderr)
            return 2
        misplaced += unix_only_misplaced(sidecar, sidecar_manifest)
    for line in misplaced:
        print(line, file=sys.stderr)
    if misplaced:
        print(
            "check_engine_deps: FAIL. A Unix-only crate is a dependency on "
            "Windows too.",
            file=sys.stderr,
        )
        return 1

    arrow = semantic_graph_inward(path, manifest)
    keystone = path.parent / KEYSTONE
    if keystone.exists():
        try:
            keystone_manifest = tomllib.loads(keystone.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            print(f"check_engine_deps: cannot read {keystone}: {error}", file=sys.stderr)
            return 2
        arrow += semantic_graph_inward(keystone, keystone_manifest)
    for line in arrow:
        print(line, file=sys.stderr)
    if arrow:
        print(
            "check_engine_deps: FAIL. blut-semantic depends on the engine and "
            "blut-types, never the reverse; keep graph-core out of both.",
            file=sys.stderr,
        )
        return 1

    dependencies = direct_dependencies(manifest)
    bad = [(t, c) for t, c in dependencies if c.replace("_", "-") in FORBIDDEN]
    for table, crate in bad:
        print(f"{path}: [{table}] {crate}: HTTP in the engine crate", file=sys.stderr)
    if bad:
        print(
            "check_engine_deps: FAIL. The engine has no HTTP client or server "
            "(ADR 0034, docs/EXPERIMENTS.md section 1). Put it in a sidecar "
            "crate under crates/ (ADR 0083).",
            file=sys.stderr,
        )
        return 1

    print(f"check_engine_deps: PASS, {len(dependencies)} direct dependencies")
    for _, crate in dependencies:
        if crate in SANCTIONED:
            print(f"  allowed: {crate} ({SANCTIONED[crate]})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
