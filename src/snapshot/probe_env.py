# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Brian Lam
"""List what a Python environment holds, without importing any of it.

BLUT runs this once as `python -I -c <this file>` in the interpreter of a
project, with a clean environment, and reads one JSON object from stdout. It
uses only the standard library modules importlib.metadata, sys, sysconfig, json,
re and ast, and never calls pip: uv's environments have none.

For each distribution it reports the name and version, its direct_url.json,
whether it is editable, the folders an editable one is imported from (from its
.pth line or from the MAPPING of setuptools' `__editable___*_finder.py`, read
with ast.literal_eval), and for a package installed from a local path the files
its RECORD lists, as [path in RECORD, absolute path], so that BLUT can hash
them.
"""

import ast
import json
import re
import sys
import sysconfig
from importlib import metadata


def canonical(name):
    """The PEP 503 form of a distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def parent(path):
    """The folder holding `path`, with `/` separators."""
    path = path.replace("\\", "/").rstrip("/")
    head, _, _ = path.rpartition("/")
    return head or "/"


def finder_roots(text):
    """Import folders from the MAPPING of a setuptools editable finder."""
    roots = []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return roots
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            targets = [node.target.id]
        else:
            continue
        if "MAPPING" not in targets or node.value is None:
            continue
        try:
            mapping = ast.literal_eval(node.value)
        except ValueError:
            continue
        if isinstance(mapping, dict):
            for value in mapping.values():
                if isinstance(value, str):
                    roots.append(parent(value))
    return roots


def pth_roots(text, site):
    """Import folders named by the path lines of a .pth file."""
    roots = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("import ") \
                or line.startswith("import\t"):
            continue
        if not (line.startswith("/") or re.match(r"^[A-Za-z]:[\\/]", line)):
            line = site.rstrip("/") + "/" + line
        roots.append(line.replace("\\", "/").rstrip("/"))
    return roots


def read_text(dist, file):
    try:
        return dist.locate_file(file).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def describe(dist):
    name = dist.metadata["Name"]
    if not name:
        return None
    entry = {
        "name": canonical(name),
        "version": dist.version or "",
        "direct_url": None,
        "editable": False,
        "roots": [],
        "files": [],
    }
    raw = dist.read_text("direct_url.json")
    if raw:
        try:
            entry["direct_url"] = json.loads(raw)
        except ValueError:
            entry["direct_url"] = None
    direct = entry["direct_url"] if isinstance(entry["direct_url"], dict) else {}
    dir_info = direct.get("dir_info") if isinstance(direct.get("dir_info"), dict) else {}
    entry["editable"] = bool(dir_info.get("editable"))
    files = list(dist.files or [])
    if entry["editable"]:
        roots = []
        for file in files:
            text_name = str(file).replace("\\", "/")
            base = text_name.rpartition("/")[2]
            if base.endswith(".pth"):
                text = read_text(dist, file)
                if text is not None:
                    site = parent(str(dist.locate_file(file)))
                    roots.extend(pth_roots(text, site))
            elif base.startswith("__editable___") and base.endswith("_finder.py"):
                text = read_text(dist, file)
                if text is not None:
                    roots.extend(finder_roots(text))
        seen = []
        for root in roots:
            if root not in seen:
                seen.append(root)
        entry["roots"] = seen
    # Built from a local path: a rebuild may keep the version, so BLUT hashes
    # the files. An "editable" install with no .pth or finder is a copy too.
    if str(direct.get("url", "")).startswith("file://") and not entry["roots"]:
        entry["files"] = sorted(
            [str(file).replace("\\", "/"), str(dist.locate_file(file)).replace("\\", "/")]
            for file in files
        )
    return entry


def main():
    packages = {}
    for dist in metadata.distributions():
        entry = describe(dist)
        # The first one on sys.path is the one an import gets.
        if entry is not None and entry["name"] not in packages:
            packages[entry["name"]] = entry
    info = sys.implementation
    out = {
        "python_version": "%d.%d.%d" % sys.version_info[:3],
        "platform": "%s-%s" % (info.cache_tag or info.name, sysconfig.get_platform()),
        "executable": sys.executable,
        "packages": [packages[name] for name in sorted(packages)],
    }
    json.dump(out, sys.stdout, sort_keys=True)
    sys.stdout.write("\n")


main()
