# Getting started

From a script you already run to an experiment that tells you whether a change
is better. Each step works on its own; stop at the one that does what you need.
The words are defined in [GLOSSARY.md](GLOSSARY.md).

1. [Get a `blut` command](#1-get-a-blut-command)
2. [Run a script under BLUT](#2-run-a-script-blut-run)
3. [Make it a recipe](#3-make-it-a-recipe)
4. [Your first experiment](#4-your-first-experiment)

`blut cookbook` and the `blut exp` subcommands below are hidden until
0.4.0-alpha.1 is released: they work, but `--help` does not list them yet.

## 1. Get a `blut` command

**The engine is a library.** The `blut` crate ships no binary: a program that
calls `blut::cli::run` with a catalog of cookbooks *is* a `blut` command. You
get one in one of two ways.

**The engine CLI, with no cookbook of your own.** `examples/blut_cli.rs` is the
whole program, three lines over an empty catalog. It has every engine command:
`run`, `plan`, `jobs`, `logs`, `queue`, `cookbook`, `exp` and the rest.

```bash
git clone https://github.com/Quitetall/blut && cd blut
cargo build --locked --release --example blut_cli
alias blut="$PWD/target/release/examples/blut_cli"   # or copy it onto your PATH as `blut`
blut --help
```

`cargo run --locked --example blut_cli -- <args>` does the same without the
build step.

**Your own binary, with compiled-in cookbooks.** Write a crate that depends on
`blut`, registers your cookbooks in a `framework::Catalog` and calls
`blut::cli::run`. `examples/first_cookbook.rs` is a complete one; the README's
[Build your own cookbook](../README.md#build-your-own-cookbook) section walks
through it. Do this when your stages are Rust code; a Python or command-line
project does not need it (step 3).

Where state goes: jobs, the run ledger and the caches live under
`$BLUT_TRAIN_DATA_DIR` (by default `~/.local/share/blut/train-data` on Linux).
Set it to a scratch folder to try things without touching your real state.

## 2. Run a script: `blut run`

```bash
blut run -- python train.py --out out
```

This runs the command as a one-node plan: the job gets an id and a directory,
the command's output is shown as it runs and kept in the job's logs, and BLUT
exits with the command's exit code. Then:

```bash
blut jobs                      # every job, newest first
blut logs JOB                   # what the job's stages printed
blut logs JOB --stage 0 -f      # follow one stage's output
```

Things worth adding as you need them:

- `--needs cpu=4,ram=16G,gpu=1` declares what the command uses. With a
  `broker.toml` every launch on the host shares one queue, and a node waits
  until what it needs is free ([GENERAL_RUNNER.md](GENERAL_RUNNER.md)).
- `--class batch` marks work that may wait behind interactive work.
- A file of commands and their dependencies runs as a DAG: `blut run ci.toml`
  (the README's [Run any host command](../README.md#run-any-host-command) has
  one). A node that declares `inputs` and `outputs` is cached.
- If the script prints `BLUT_METRIC` lines, or uses `blut_sdk.track`
  (`import blut_sdk.track as wandb`), its metrics are kept with the job
  (CONTRACT.md, [TRACKING.md](TRACKING.md)).

## 3. Make it a recipe

A recipe is a named plan with typed arguments, so you can rerun it by name,
check its arguments before it starts and get cache hits on stages whose inputs
did not change. There are two ways to write one.

**A cookbook folder, any language.** Put a `blut-cookbook.toml` beside your
library or program. It declares each node's command or Python function, its
arguments, inputs and outputs, and `recipes/*.json` wire nodes into plans. The
project keeps working without BLUT. [COOKBOOK_FORMAT.md](COOKBOOK_FORMAT.md) is
the reference, and [`examples/cookbooks`](../examples/cookbooks) holds two
complete ones: `tinyclf` (a Python library) and `spikes` (a Rust program).

```bash
blut cookbook check examples/cookbooks/tinyclf --run   # does it work without BLUT?
blut cookbook add examples/cookbooks/tinyclf           # install a pinned copy
blut recipe list                                       # shows tinyclf.fit_and_score
blut recipe run tinyclf.fit_and_score
blut cookbook run tinyclf.train --in data=examples/cookbooks/tinyclf/samples/train.csv --set shrink=0.2
```

**A compiled cookbook, in Rust.** Implement `framework::Stage` for each step,
build a `Plan` in a type that implements `recipes::Recipe`, register it with
`register_recipe!` and return it from your `framework::Cookbook`. Wrong wiring
is a compile error. `examples/first_cookbook.rs` has one stage, recipe and
cookbook of each; `cargo run --locked --example first_cookbook` runs it twice
and shows the second run served from the cache. `use blut::prelude::*;`
brings the traits and types it uses into scope (API.md, "Preview surface").

## 4. Your first experiment

An experiment answers one question: is this change better than the model you
have? You declare the target, a scoring function and the metric; BLUT trains
the current model (the champion) and the change (an arm), scores both on the
same items, and gives a verdict: promote, reject or indeterminate.

[FIRST_EXPERIMENT.md](FIRST_EXPERIMENT.md) walks through it with
[`examples/script-arm`](../examples/script-arm), a plain PyTorch training script
and a changed copy of it:

```bash
blut exp init digits --script train.py --score score.py:score --metric accuracy:higher:0.002
blut exp champion set digits --train --reason "first baseline"
blut exp try train_v2.py
blut exp verdict digits train-v2
```

After that, [EXPERIMENTS.md](EXPERIMENTS.md) has every `blut exp` command and
says what a verdict does and does not claim.
