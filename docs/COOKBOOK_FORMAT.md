# Cookbook format v0.1

A cookbook is a folder with a `blut-cookbook.toml`. The rest of the folder is an
ordinary project: a Python package, a Rust crate, a few scripts. The file says
how to run its programs. It names no BLUT code, and BLUT loads none of the
folder's code: reading a cookbook reads this one file and starts nothing, not
git, not an interpreter, not a build.

The types are in `blut_types::cookbook`. The parser is `blut::cookbooks::manifest`
and the command-line rules are `blut::cookbooks::argv`; each is the only
implementation of its rules, and a script that an experiment trains uses the
same declaration and the same checks (docs/EXPERIMENTS.md, D15).

The two examples at the end are complete. Their manifests are also the test
fixtures in `tests/fixtures/cookbooks/manifest/`, and a test checks that this
document shows them byte for byte. The examples, like any cookbook, may use any
licence; these are Apache-2.0.

## Versions

`schema = "blut.cookbook/v0.1"` is required and must be exact. A binary lists
the versions it reads, and refuses any other, naming them. A version never
changes meaning: v0.1 means what this document says for as long as any binary
reads it. An addition, such as a new key, makes v0.2.

## The file

| Key | Required | Meaning |
|---|---|---|
| `schema` | yes | exactly `"blut.cookbook/v0.1"` |
| `name` | yes | lower-case letters, digits, `-` and `_`, starting with a letter or digit; no dot. The first half of every id. It may not start with `exp-`, which names an experiment's scripts |
| `version`, `about` | no | labels for people. Identity is the content hash of the copy |
| `include`, `exclude` | no | files to add to the copy although git ignores them, or to leave out |
| `[env] python` | for Python | what `python` means: a path in the folder, or a program on PATH |
| `[env] lock` | no | a lock file to record and compare with |
| `[env] allow_editable` | no | editable packages outside the folder that are accepted |
| `[[node]]` | at least one | see below |

| Node key | Required | Meaning |
|---|---|---|
| `id` | yes | the second half of the id, unique in the file: `tinyclf.train` |
| `run` | one of the two | the program and its arguments as a list. Never a shell string |
| `call` | one of the two | a Python function, `"module:function"` |
| `about` | no | one line |
| `[node.args]` | no | `name = { type, default, choices, min, max, off, about }`, or just `name = 0.001` |
| `[node.in]` | no | `name = { kind, sample }`, or `name = "kind"` |
| `[node.out]` | yes | `name = { kind, path, from, loader }`, or `name = "kind"` |
| `needs` | no | host needs, such as `gpu=1,vram=8G`. A default that a caller may change |
| `data` | no | large files in the project, used in place and pinned by hash |
| `env_pass` | no | names of environment variables to pass. Values are never stored |
| `smoke` | no | argument values that make the node finish in seconds, for a preflight and for the standalone check |

### Arguments

Types: `int`, `float`, `str`, `bool`, `list`, `json`. The short form
`lr = 0.001` gives the default, and its type comes from the value: `0.001` is a
float, `3000` an int, `[64, 64]` a list. In the full form, `type` may be left out
when the default gives it.

- No default means required. A default of `null` means "left out".
- A default must match its type, its `choices` and its `min` and `max`. Only
  numbers have `min` and `max`.
- A `bool` needs a default. With default `true`, give `off`, the flag that
  turns it off, such as `"--no-amp"`. Without one, setting it to false is
  refused when the command line is made, naming the argument, because a flag
  that cannot be passed would otherwise be dropped in silence.
- `smoke` names declared arguments, with values that pass the same checks.
- No argument may be called `in`: a plan puts a node's inputs there.
- The declared default wins over the program's own, because it is passed
  explicitly.

### Inputs and outputs

A kind is words joined by dots, `<word>(.<word>)*`; a word is letters, digits,
`_` and `-`. Kinds are compared for equality. New ones start with the cookbook's
name. Two belong to the engine: `blut.items`, raw per-item scores
(docs/SCORECARD.md), and `eval.report`.

- An input's `sample` is a small example in the folder, used by the standalone
  check.
- An output's `path` is where it is, relative to the output directory: by
  default its name; `.` is the whole directory. `from` names a file or folder
  the program writes in its own copy of the project, which is moved there after
  it exits. `loader` is `file.py:function`, the function that rebuilds a model
  from it.

### Paths

`include`, `exclude`, `[env] lock`, `[env] python` when it has a slash, `sample`,
`path`, `from`, the file of `loader`, and `data` are relative to the folder and
stay inside it: no absolute path, no `~`, no `..`. In an experiment or arm file,
`data` may also be an absolute path or start with `~/`.

### What is refused

Every problem in the file is reported at once, each with its line.

- An unknown key, with the closest known one: ``unknown key `neds`; did you mean
  `needs`?``.
- A reserved key, by name: `service`, `hosts`, `image`, `ui`, `replaces`,
  `predict`, `optional`, `many` and `stdout` are kept for later versions:
  `'service' is reserved and not supported in v0.1`.
- `run` as a string, with the list it should be; `run` and `call` together, or
  neither.
- An unknown placeholder, `{args}` inside a longer element, and a placeholder
  naming an argument, input or output that is not declared.
- An input that `run` never names, and, with `run`, an argument that never
  reaches the program (no `{args}` and no `{args.NAME}`).
- With `call`: two arguments, inputs or outputs of the same name, since they
  are all keyword arguments.
- `needs` that does not parse; an `env_pass` name that holds a credential (such
  as `HF_TOKEN`) or is BLUT's own (`BLUT_*`).

An output that `run` does not name, through `{out.NAME}`, `{out}` or `from`, is
a warning: the program may find the directory in `$BLUT_OUT_DIR`.

## How the command line is made

| Placeholder | Becomes |
|---|---|
| `{args}` | every argument, in name order, by the table below. It must be an element of its own |
| `{args.lr}` | one value |
| `{in.data}` | the input's path |
| `{out.model}` | a path in the output directory. The program creates a file or a folder there |
| `{out}` | the output directory itself, which exists and is empty |
| `{seed}` | the trial's seed |

`{{` and `}}` are literal braces. `{helper}` and `{model_code}` belong to the
engine, and a declaration may not use them.

| Value in `{args}` | Becomes |
|---|---|
| number, string | `--name value` |
| list | `--name a b c`, each item its own argument; an empty list gives nothing |
| json | `--name '{"compact":"json"}'` |
| null | nothing |
| bool equal to its default | nothing |
| `true`, default `false` | `--name` |
| `false`, default `true` | the flag in `off`, such as `--no-amp`. Without `off` it is an error: it is never dropped |

A placeholder fills part of one element, and a value stays one argument whatever
it contains: spaces, quotes, `$` and newlines included. The result is never
split and never passed to a shell. An argument named `seed` takes the trial's
seed.

With `call`, the function gets every argument, input path and output path as a
keyword argument, so `true`, `null` and lists arrive unchanged. BLUT starts it as

```text
python -c 'import importlib, json, sys; m, f = sys.argv[1].split(":"); getattr(importlib.import_module(m), f)(**json.loads(sys.argv[2]))' module:function '<json>'
```

and the same line works in any shell.

The program, the first element, is resolved once:

- `python` becomes the environment's interpreter;
- a name with a slash is a file in the copy of the project, and is made
  absolute, so the line names that one file whatever folder it is started
  from. (`systemd-run` looks a relative program up in its own folder, not the
  unit's working directory; the systemd backend corrects for that too, #180.);
- any other name is looked up on PATH.

## What a program gets and gives

It runs in its own writable copy of the project, with declared `data` linked in
at the same relative paths. The environment is clean, as for command nodes, with
the environment's `bin` first on PATH and the copy's import folders first on
PYTHONPATH. A node with no GPU need sees no GPU.

- Required: exit 0 and create every declared output. A program that writes to a
  fixed place says so with `from`.
- Optional: print `BLUT_METRIC {"step": 10, "total": 3000, "loss": 0.4}` lines
  for curves, NaN stops and a time estimate (CONTRACT.md §2). A tqdm bar gives
  progress too.
- Optional: read `BLUT_OUT_DIR`, `BLUT_SEED`, `BLUT_SMOKE`, and the checkpoint
  variables of CONTRACT.md §8 to resume after an interruption.

BLUT does not sandbox a node. It runs as you, contained in memory and process
tree only.

## The standalone rule

A cookbook must be useful with BLUT not installed:

1. its library is imported or linked the normal way for its language, and does
   not depend on `blut`, `blut-types` or `blut-sdk`;
2. every node runs from a plain shell, with no BLUT variable set;
3. inside BLUT the same program runs. There is no second implementation.

Rule 3 holds by construction: the stage starts the command line made by the
rules above, and the same line, quoted for a POSIX shell, is what a person
pastes. Rules 1 and 2 are checked by running the program without BLUT, not by a
promise in the file, and a cookbook is called standalone only once that check
has passed. The check needs a `sample` for each input; without one, standalone
is not proven.

Cookbooks compiled in through the `Cookbook` trait keep working. They link
`blut` by construction, so they make no standalone claim. To get one, keep the
library in its own crate and let the compiled-in crate, a manifest, or both,
wrap it.

## Known limits of v0.1

- No optional input, no input that takes any number of files, and no output
  read from stdout. Write a small function or script around such a program. The
  key names are reserved.
- Cookbook nodes connect to cookbook nodes, not to compiled stages.
- A cookbook node is not an experiment's target by name. Use a script target.
- Recipes take no arguments.

Also left out: containers, building environments, downloading cookbooks,
dependencies between cookbooks, per-node versions, wildcard kinds, icons and
categories. Timeouts, retries and placement belong to the plan, and seeds,
metrics and budgets to the experiment.

## Example: a Python library

`tinyclf/`, in full. It has no dependencies, so it is also a test fixture and a
template. Its nodes are two of its own functions; it has no command line.

`pyproject.toml`

```toml
[project]
name = "tinyclf"
version = "0.1.0"
description = "Nearest-centroid classifier for small tables"
requires-python = ">=3.10"
dependencies = []

[build-system]
requires = ["setuptools>=69"]
build-backend = "setuptools.build_meta"
```

`src/tinyclf/__init__.py`

```python
"""Nearest-centroid classifier for small tables. A row is (id, label, [x, ...])."""
import csv
import json


def fit(rows, shrink=0.0):
    """Returns {label: centroid}, each pulled `shrink` of the way towards the mean."""
    groups = {}
    for _, label, x in rows:
        groups.setdefault(label, []).append(x)
    everything = [x for _, _, x in rows]
    mean = [sum(col) / len(col) for col in zip(*everything)]
    model = {}
    for label, xs in groups.items():
        centroid = [sum(col) / len(col) for col in zip(*xs)]
        model[label] = [(1 - shrink) * c + shrink * m for c, m in zip(centroid, mean)]
    return model


def predict(model, x):
    """The label whose centroid is nearest to x."""
    return min(sorted(model), key=lambda k: sum((a - b) ** 2 for a, b in zip(model[k], x)))


def read_rows(path):
    with open(path, newline="") as f:
        return [(r[0], r[1], [float(v) for v in r[2:]]) for r in csv.reader(f)]


def train(data, model, shrink=0.0):
    """Fit the CSV file `data` and write the model to the file `model`."""
    with open(model, "w") as f:
        json.dump(fit(read_rows(data), shrink), f)


def score(model, data, items):
    """Write one line per row of `data` to the file `items`: was the model right?"""
    with open(model) as f:
        fitted = json.load(f)
    with open(items, "w") as f:
        for row_id, label, x in read_rows(data):
            right = float(predict(fitted, x) == label)
            f.write(json.dumps({"id": row_id, "scores": {"accuracy": right}}) + "\n")
```

`blut-cookbook.toml`

```toml
schema = "blut.cookbook/v0.1"
name = "tinyclf"
version = "0.1.0"
about = "Nearest-centroid classifier for small tables"

[env]
python = "python3"

[[node]]
id = "train"
about = "Fit a model to a CSV of id,label,x..."
call = "tinyclf:train"
needs = "cpu=1,ram=256M"

[node.args]
shrink = { type = "float", default = 0.0, min = 0.0, max = 1.0, about = "pull each centroid towards the mean" }

[node.in]
data = { kind = "tinyclf.table", sample = "samples/train.csv" }

[node.out]
model = "tinyclf.model"

[[node]]
id = "score"
about = "One result per test row"
call = "tinyclf:score"
needs = "cpu=1,ram=256M"

[node.in]
model = { kind = "tinyclf.model", sample = "samples/model.json" }
data = { kind = "tinyclf.table", sample = "samples/test.csv" }

[node.out]
items = "blut.items"
```

`samples/train.csv` and `samples/test.csv` hold rows such as
`test-000,a,-0.634,-0.741`. `samples/model.json` is the output of the first node.

Without BLUT: `from tinyclf import fit, predict`, or
`tinyclf.train("samples/train.csv", "model.json")`, or the `python -c` line
above with `tinyclf:train` and `'{"data": "samples/train.csv", "model": "model.json", "shrink": 0.0}'`.

## Example: a compiled Rust program

`spikes/`, in full.

`Cargo.toml`

```toml
[package]
name = "spikes"
version = "0.1.0"
edition = "2024"
description = "Threshold-crossing detector for one-channel signals"
license = "Apache-2.0"

[dependencies]

[workspace]
```

`src/lib.rs`, the library:

```rust
//! Threshold-crossing detector for one-channel signals.

/// Sample indices where `signal` rises through `threshold`, at least
/// `refractory` samples apart.
pub fn detect(signal: &[f32], threshold: f32, refractory: usize) -> Vec<usize> {
    let mut events: Vec<usize> = Vec::new();
    for i in 1..signal.len() {
        let rises = signal[i - 1] < threshold && signal[i] >= threshold;
        let clear = events.last().is_none_or(|last| i - last >= refractory);
        if rises && clear {
            events.push(i);
        }
    }
    events
}
```

`src/main.rs`

```rust
//! Command line: spikes detect --signal F --threshold X --refractory N --out F
//! The signal is little-endian f32; the output is one sample index per line.
use std::{collections::HashMap, error::Error, fs};

fn main() -> Result<(), Box<dyn Error>> {
    let mut words = std::env::args().skip(1);
    if words.next().as_deref() != Some("detect") {
        return Err("usage: spikes detect --signal F --threshold X --refractory N --out F".into());
    }
    let mut flags: HashMap<String, String> = HashMap::new();
    while let Some(name) = words.next() {
        let value = words.next().ok_or_else(|| format!("{name} needs a value"))?;
        flags.insert(name, value);
    }
    let flag = |name: &str| flags.get(name).ok_or_else(|| format!("missing {name}"));

    let threshold: f32 = flag("--threshold")?.parse()?;
    let refractory: usize = flag("--refractory")?.parse()?;
    let signal: Vec<f32> = fs::read(flag("--signal")?)?
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let lines: String = spikes::detect(&signal, threshold, refractory)
        .iter()
        .map(|i| format!("{i}\n"))
        .collect();
    fs::write(flag("--out")?, lines)?;
    Ok(())
}
```

`blut-cookbook.toml`

```toml
schema = "blut.cookbook/v0.1"
name = "spikes"
version = "0.1.0"
about = "Threshold-crossing detector for one-channel signals"
include = ["target/release/spikes"]

[[node]]
id = "detect"
about = "Sample index of each event"
run = ["target/release/spikes", "detect", "--signal", "{in.signal}", "--out", "{out.events}", "{args}"]
needs = "cpu=1,ram=128M"

[node.args]
threshold = { type = "float", default = 4.0 }
refractory = { type = "int", default = 30, min = 1 }

[node.in]
signal = { kind = "spikes.f32le", sample = "samples/tiny.f32" }

[node.out]
events = { kind = "spikes.events" }
```

`include` is there because git ignores `target/`. You build the program; BLUT
never builds it. The program's bytes are part of the pinned hash, so a rebuild
is a new version.

Without BLUT: `spikes::detect(&signal, 4.0, 30)` from any Rust program, or
`target/release/spikes detect --signal samples/tiny.f32 --threshold 4 --refractory 30 --out events`.
