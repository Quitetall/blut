# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Brian Lam
"""Read a Python script's text without running it.

BLUT runs this as `python -I -c <this file> MODE ...` and reads one JSON object
from stdout. The script is parsed with `ast`; nothing in it is imported or run.
Only the standard library is used, and Python 3.10 is enough.

    read FILE
        What the script says about itself: its argparse arguments, the string
        defaults and literals that name existing paths, its top-level
        functions, its `__main__` guard, whether it mentions a seed, the
        calls that fetch data or weights by name, and the literal paths given
        to calls that save a model (torch.save, save_pretrained and the like).

    closure ROOT FILE [IMPORT_ROOT ...]
        FILE and every file of the project ROOT it imports, through the import
        folders, as paths relative to ROOT. Imports under the `__main__` guard
        are left out.
"""

import ast
import json
import os
import re
import sys

FETCH_CALLS = {
    "load_dataset",
    "from_pretrained",
    "hf_hub_download",
    "snapshot_download",
    "urlretrieve",
}
SAVE_CALLS = {
    "save",
    "save_pretrained",
    "save_model",
    "save_weights",
    "save_file",
    "dump",
}
BOOL_ACTIONS = {"store_true", "store_false", "BooleanOptionalAction"}
IGNORED_ACTIONS = {"help", "version"}
EXTENSION_SUFFIXES = (".so", ".pyd", ".dylib")


def parse(path):
    with open(path, "rb") as handle:
        source = handle.read()
    return source, ast.parse(source, filename=path)


def is_main_guard(node):
    """`if __name__ == "__main__":`, either way round."""
    if not isinstance(node, ast.If):
        return False
    test = node.test
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1
            and isinstance(test.ops[0], ast.Eq)):
        return False
    sides = [test.left, test.comparators[0]]
    names = [s for s in sides if isinstance(s, ast.Name) and s.id == "__name__"]
    consts = [s for s in sides if isinstance(s, ast.Constant) and s.value == "__main__"]
    return len(names) == 1 and len(consts) == 1


def call_name(func):
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        inner = dotted(node.value)
        return inner + "." + node.attr if inner else None
    return None


def names_path(value, base):
    """Whether the string `value` names an existing file or folder."""
    if not isinstance(value, str) or not value or len(value) > 4096:
        return False
    if "\n" in value or "\0" in value or value in (".", "..", "/", "~"):
        return False
    if "/" not in value and "." not in value:
        return False
    path = os.path.expanduser(value)
    if not os.path.isabs(path):
        path = os.path.join(base, path)
    try:
        return os.path.exists(path)
    except (OSError, ValueError):
        return False


class Unreadable(Exception):
    pass


def literal(node, what):
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        raise Unreadable("%s is computed" % what)


def json_value(value, what):
    """`value` as JSON, or Unreadable."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise Unreadable("%s is not a finite number" % what)
        return value
    if isinstance(value, (list, tuple)):
        return [json_value(v, what) for v in value]
    raise Unreadable("%s is a %s" % (what, type(value).__name__))


def read_argument(call, base):
    """One add_argument call as a dict, or Unreadable."""
    strings = []
    for arg in call.args:
        if not (isinstance(arg, ast.Constant) and isinstance(arg.value, str)):
            raise Unreadable("its name is computed")
        strings.append(arg.value)
    if not strings or not all(s.startswith("-") for s in strings):
        raise Unreadable("positional argument %s" % (strings[0] if strings else "?"))
    keywords = {}
    for kw in call.keywords:
        if kw.arg is None:
            raise Unreadable("it takes **keywords")
        keywords[kw.arg] = kw.value
    longs = [s for s in strings if s.startswith("--")]
    flag = longs[0] if longs else strings[0]
    if "dest" in keywords:
        dest = literal(keywords["dest"], "dest")
        if not isinstance(dest, str):
            raise Unreadable("dest is not text")
    else:
        dest = flag.lstrip("-").replace("-", "_")
    entry = {"name": dest, "flag": flag, "flags": strings, "line": call.lineno}

    action = None
    if "action" in keywords:
        node = keywords["action"]
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            action = node.value
        elif dotted(node) in ("argparse.BooleanOptionalAction", "BooleanOptionalAction"):
            action = "BooleanOptionalAction"
        else:
            raise Unreadable("action is %s" % (dotted(node) or "computed"))
    if action in IGNORED_ACTIONS:
        return None
    if action not in (None, "store") and action not in BOOL_ACTIONS:
        raise Unreadable("action %s" % action)

    has_default = "default" in keywords
    default = literal(keywords["default"], "default") if has_default else None
    default = json_value(default, "default")
    if "help" in keywords:
        node = keywords["help"]
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            entry["about"] = node.value.strip().split("\n")[0]
    if "choices" in keywords:
        choices = json_value(literal(keywords["choices"], "choices"), "choices")
        if not isinstance(choices, list):
            raise Unreadable("choices are not a list")
        entry["choices"] = choices
    required = False
    if "required" in keywords:
        required = literal(keywords["required"], "required") is True

    if action in BOOL_ACTIONS:
        entry["type"] = "bool"
        if action == "store_true":
            entry["default"] = bool(default) if has_default else False
        elif action == "store_false":
            entry["default"] = bool(default) if has_default else True
            entry["off"] = flag
        else:
            entry["default"] = bool(default) if has_default else False
            entry["off"] = "--no-" + flag[2:] if flag.startswith("--") else None
        return entry

    nargs = None
    if "nargs" in keywords:
        nargs = literal(keywords["nargs"], "nargs")
        if nargs not in ("*", "+", "?") and not (isinstance(nargs, int) and nargs >= 0):
            raise Unreadable("nargs %r" % (nargs,))
    ty = None
    if "type" in keywords:
        name = dotted(keywords["type"])
        if name in ("int",):
            ty = "int"
        elif name in ("float",):
            ty = "float"
        elif name in ("str", "Path", "pathlib.Path"):
            ty = "str"
        else:
            raise Unreadable("type=%s" % (name or "computed"))
    elif has_default and default is not None and not isinstance(default, (str, list)):
        raise Unreadable("default %r has no type=" % (default,))
    else:
        ty = "str"
    if nargs in ("*", "+") or isinstance(nargs, int):
        entry["type"] = "list"
        entry["item"] = ty
    else:
        entry["type"] = ty
    if not required:
        entry["default"] = default
    if entry["type"] == "str" and isinstance(default, str) and names_path(default, base):
        entry["path"] = default
    return entry


def collect_calls(tree):
    """Every call in the file, in source order."""
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    calls.sort(key=lambda c: (c.lineno, c.col_offset))
    return calls


def read(path):
    base = os.path.dirname(os.path.abspath(path))
    source, tree = parse(path)
    facts = {
        "args": [],
        "unreadable": [],
        "flags": [],
        "functions": [],
        "main_guard": False,
        "mentions_seed": re.search(rb"seed", source, re.IGNORECASE) is not None,
        "path_literals": [],
        "fetches": [],
        "saves": [],
    }
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            facts["functions"].append(node.name)
        elif is_main_guard(node):
            facts["main_guard"] = True
    argument_strings = set()
    for call in collect_calls(tree):
        name = call_name(call.func)
        if name == "add_argument":
            for arg in call.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) \
                        and arg.value.startswith("-") and arg.value not in facts["flags"]:
                    facts["flags"].append(arg.value)
            for kw in call.keywords:
                if kw.arg == "default" and isinstance(kw.value, ast.Constant):
                    argument_strings.add(id(kw.value))
            try:
                entry = read_argument(call, base)
            except Unreadable as why:
                label = next((a.value for a in call.args if isinstance(a, ast.Constant)
                              and isinstance(a.value, str)), "?")
                facts["unreadable"].append("line %d: %s: %s" % (call.lineno, label, why))
                continue
            if entry is not None:
                facts["args"].append(entry)
            continue
        fetch = name in FETCH_CALLS or any(
            kw.arg == "download" and isinstance(kw.value, ast.Constant) and kw.value.value is True
            for kw in call.keywords)
        if fetch:
            first = next((a.value for a in call.args if isinstance(a, ast.Constant)
                          and isinstance(a.value, str)), None)
            shown = "%s(%r)" % (name or "call", first) if first is not None else "%s(...)" % (name or "call")
            facts["fetches"].append("line %d: %s" % (call.lineno, shown))
        if name in SAVE_CALLS:
            values = list(call.args) + [kw.value for kw in call.keywords]
            for value in values:
                if isinstance(value, ast.Constant) and isinstance(value.value, str) \
                        and value.value and value.value not in facts["saves"]:
                    facts["saves"].append(value.value)
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                docstrings.add(id(body[0].value))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) \
                and id(node) not in docstrings and id(node) not in argument_strings \
                and names_path(node.value, base) and node.value not in facts["path_literals"]:
            facts["path_literals"].append(node.value)
    return facts


# ── the import closure ─────────────────────────────────────────────────────


def imports(tree):
    """(module, level, names) of every import outside the `__main__` guard."""
    found = []

    def visit(node, top):
        for child in ast.iter_child_nodes(node):
            if top and is_main_guard(child):
                # Its else branch still runs on import.
                for other in child.orelse:
                    visit_one(other)
                continue
            visit_one(child)

    def visit_one(node):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((alias.name, 0, []))
        elif isinstance(node, ast.ImportFrom):
            found.append((node.module or "", node.level, [a.name for a in node.names]))
        visit(node, False)

    visit(tree, True)
    return found


def inside(path, root):
    try:
        return os.path.commonpath([os.path.realpath(path), root]) == root
    except ValueError:
        return False


def module_files(base, parts):
    """The files a module `parts` resolves to under the folder `base`."""
    if not parts or not os.path.isdir(base):
        return []
    found = []
    directory = os.path.join(base, *parts[:-1])
    # Parent packages run their __init__.py first.
    for depth in range(1, len(parts)):
        init = os.path.join(base, *parts[:depth], "__init__.py")
        if not os.path.isdir(os.path.join(base, *parts[:depth])):
            return []
        if os.path.isfile(init):
            found.append(init)
    last = parts[-1]
    package = os.path.join(directory, last)
    module = os.path.join(directory, last + ".py")
    if os.path.isfile(os.path.join(package, "__init__.py")):
        return found + [os.path.join(package, "__init__.py")]
    if os.path.isfile(module):
        return found + [module]
    if os.path.isdir(directory):
        for name in sorted(os.listdir(directory)):
            if is_extension(name, last):
                return found + [os.path.join(directory, name)]
    if os.path.isdir(package):
        return found  # a namespace package: its parents only
    return []


def is_extension(name, module):
    """Whether `name` is the compiled module `module`, such as
    `_native.abi3.so` or `_native.cpython-312-x86_64-linux-gnu.so`."""
    return any(
        name == module + ext or (name.startswith(module + ".") and name.endswith(ext))
        for ext in EXTENSION_SUFFIXES
    )


def closure(root, file, roots):
    root = os.path.realpath(root)
    roots = roots or ["."]
    bases = [os.path.normpath(os.path.join(root, r)) for r in roots]
    start = os.path.normpath(os.path.join(root, file))
    seen = []
    queue = [start]
    while queue:
        path = queue.pop(0)
        if path in seen:
            continue
        seen.append(path)
        if not path.endswith(".py"):
            continue
        try:
            _, tree = parse(path)
        except (OSError, SyntaxError, ValueError):
            continue
        here = os.path.dirname(path)
        for module, level, names in imports(tree):
            parts = [p for p in module.split(".") if p]
            if level:
                base = here
                for _ in range(level - 1):
                    base = os.path.dirname(base)
                candidates = [base]
            else:
                candidates = bases
            for base in candidates:
                hits = module_files(base, parts) if parts else []
                if hits is None:
                    hits = []
                extra = []
                for name in names:
                    if name == "*":
                        continue
                    sub = module_files(base, parts + [name])
                    if sub:
                        extra.extend(sub)
                if not hits and not extra:
                    continue
                for hit in hits + extra:
                    if inside(hit, root) and hit not in seen and hit not in queue:
                        queue.append(hit)
                break
    rel = sorted(os.path.relpath(p, root).replace(os.sep, "/") for p in seen if inside(p, root))
    return rel


def main(argv):
    if len(argv) >= 2 and argv[0] == "read":
        out = read(argv[1])
    elif len(argv) >= 3 and argv[0] == "closure":
        out = closure(argv[1], argv[2], argv[3:])
    else:
        sys.stderr.write("usage: read FILE | closure ROOT FILE [IMPORT_ROOT ...]\n")
        return 2
    json.dump(out, sys.stdout, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
