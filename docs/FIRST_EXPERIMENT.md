# Your first experiment

From a plain training script to a verdict: is the new script better than the
one you have? This walks through it with the three files in
[`examples/script-arm`](../examples/script-arm): `train.py`, a digit classifier
in plain PyTorch, `train_v2.py`, the same with two convolution layers, and
`score.py`, which scores a model on the test images.

The `blut exp` commands are hidden until 0.4 is released. They work now; they are
not in `blut --help` yet.

**Where the output comes from.** Every block that starts with `$ blut` below is
what those commands printed when the test `tests/exp_script_e2e.rs`
(`the_first_experiment_guide_shows_a_real_run`) ran them, and the test fails when
this file and a new run differ. CI has no GPU and no torch, so that run used the
standard-library twin of these scripts in `tests/fixtures/script_arm`: the
numbers are a toy model's, not a digit classifier's. Paths are shown as if the
project were `/home/you/digits` and the machine `myhost`; BLUT's log lines, and
the five lines it prints for each job it starts, are left out.

## 1. The project

What BLUT needs from a script, all in one place:

| Need | Why | Without it |
|---|---|---|
| `load_model(path)` that rebuilds the model `main()` saved | a saved state dict cannot be loaded without its class | refused, with the function to add |
| `if __name__ == "__main__":` | scoring imports the file; without the guard it would train again | refused, with the line to add |
| an `--out` argument | BLUT collects the model from there | refused, naming the files it did write |
| a `--seed` argument | several seeds | one seed only, so the answer is about one checkpoint |
| a `--steps` or `--epochs` argument | a 50-step check that also tests saving and scoring | the check stops early and says what it did not reach |

`score.py` has a function `score(model, device)` that yields one
`(item id, {metric: value})` per test image. One result per item is what lets
even one training run give an answer.

Both scripts still work without BLUT: `python train.py --out out`, then
`python score.py out`. The project is a git work tree with its environment in
`.venv`; `data/` holds `train.npz` and `test.npz` (`python make_data.py` writes
made-up ones).

## 2. Declare the experiment

`exp init` reads the two files; it runs neither.

```text
$ blut exp init digits --script train.py --score score.py:score --metric accuracy:higher:0.002
train.py   (read, not run)   lr = 0.001, steps = 300, width = 128; --seed and --out; load_model(path); data/train.txt
score.py   (read, not run)   score; data/test.txt
wrote experiments/digits/experiment.toml. Check its [target] table, then:
  blut exp champion set digits --train --reason "first baseline"
```

`--metric accuracy:higher:0.002` says that higher accuracy is better, and that a
gain below 0.2 points is not worth having. Read the `[target]` table of
`experiments/digits/experiment.toml` it wrote: the command line, the arguments
with their defaults, the data and the interpreter.

## 3. The first champion

The champion is the model to beat. `--train` trains `train.py` with the five
seeds the experiment lists, after a preflight: BLUT copies the project, checks
the scripts, and runs 50 steps, saving and scoring included.

```text
$ blut exp champion set digits --train --reason "first baseline" --foreground
arm `champion-0`: 5 seed(s) [0, 1, 2, 3, 4] (every listed seed: one trains in about 1 s by its preflight); one seed trains in about 1 s; hard timeout 60 min
trial digits.champion-0.s0: driving it in this process
trial digits.champion-0.s0: train job 20261218-063429-474533654, attempt 1
trial digits.champion-0.s0: eval job 20261218-063429-598592769, attempt 1
the champion of digits is now 2e76971f7d12d01f3ec68cd847a95a9af62f57562836a10f75d039ed94cc6ed5
trial digits.champion-0.s0: Completed
trial digits.champion-0.s1: driving it in this process
trial digits.champion-0.s1: train job 20261218-063429-771947960, attempt 1
trial digits.champion-0.s1: eval job 20261218-063429-897676893, attempt 1
trial digits.champion-0.s1: champion-eval job 20261218-063430-049384773, attempt 1
trial digits.champion-0.s1: Completed
trial digits.champion-0.s2: driving it in this process
trial digits.champion-0.s2: train job 20261218-063430-120306295, attempt 1
trial digits.champion-0.s2: eval job 20261218-063430-248460089, attempt 1
trial digits.champion-0.s2: champion-eval job 20261218-063430-409442094, attempt 1
trial digits.champion-0.s2: Completed
trial digits.champion-0.s3: driving it in this process
trial digits.champion-0.s3: train job 20261218-063430-480438652, attempt 1
trial digits.champion-0.s3: eval job 20261218-063430-610554201, attempt 1
trial digits.champion-0.s3: champion-eval job 20261218-063430-771576868, attempt 1
trial digits.champion-0.s3: Completed
trial digits.champion-0.s4: driving it in this process
trial digits.champion-0.s4: train job 20261218-063430-844542224, attempt 1
trial digits.champion-0.s4: eval job 20261218-063430-969630398, attempt 1
trial digits.champion-0.s4: champion-eval job 20261218-063431-131452450, attempt 1
trial digits.champion-0.s4: Completed
queued: digits.champion-0.s0 digits.champion-0.s1 digits.champion-0.s2 digits.champion-0.s3 digits.champion-0.s4
```

`--foreground` runs the trials in this terminal, one after another. Without it
they run as user services, and the command follows them until you press Ctrl-C;
the trials go on.

## 4. A challenger

Copy the script and change it:

```text
cp train.py train_v2.py
$EDITOR train_v2.py
```

One command makes it an arm named after the file, checks it, trains five seeds
and scores them:

```text
$ blut exp try train_v2.py --foreground
wrote /home/you/digits/experiments/digits/arms/train-v2.toml (aebccc676067)
preflight of train-v2: passed
  Note: suite files: score.py
  Note: 300 steps take about 0 s (50 smoke steps × 6: steps is 300, not 50)
arm `train-v2`: 5 seed(s) [0, 1, 2, 3, 4] (every listed seed: one trains in about 1 s by its preflight); one seed trains in about 1 s; hard timeout 60 min
trial digits.train-v2.s0: driving it in this process
trial digits.train-v2.s0: train job 20261218-063431-855107875, attempt 1
trial digits.train-v2.s0: eval job 20261218-063431-987683556, attempt 1
trial digits.train-v2.s0: champion-eval job 20261218-063432-152267832, attempt 1
no verdict on train-v2 yet: trial digits.train-v2.s1 has not finished
trial digits.train-v2.s0: Completed
trial digits.train-v2.s1: driving it in this process
trial digits.train-v2.s1: train job 20261218-063432-484996989, attempt 1
trial digits.train-v2.s1: eval job 20261218-063432-620470816, attempt 1
trial digits.train-v2.s1: champion-eval job 20261218-063432-783452201, attempt 1
no verdict on train-v2 yet: trial digits.train-v2.s2 has not finished
trial digits.train-v2.s1: Completed
trial digits.train-v2.s2: driving it in this process
trial digits.train-v2.s2: train job 20261218-063433-114274475, attempt 1
trial digits.train-v2.s2: eval job 20261218-063433-247087884, attempt 1
trial digits.train-v2.s2: champion-eval job 20261218-063433-415041818, attempt 1
no verdict on train-v2 yet: trial digits.train-v2.s3 has not finished
trial digits.train-v2.s2: Completed
trial digits.train-v2.s3: driving it in this process
trial digits.train-v2.s3: train job 20261218-063433-505943395, attempt 1
trial digits.train-v2.s3: eval job 20261218-063433-651359522, attempt 1
trial digits.train-v2.s3: champion-eval job 20261218-063433-818925089, attempt 1
no verdict on train-v2 yet: trial digits.train-v2.s4 has not finished
trial digits.train-v2.s3: Completed
trial digits.train-v2.s4: driving it in this process
trial digits.train-v2.s4: train job 20261218-063433-913420745, attempt 1
trial digits.train-v2.s4: eval job 20261218-063434-056827095, attempt 1
trial digits.train-v2.s4: champion-eval job 20261218-063434-238451402, attempt 1
trial digits.train-v2.s4: Completed
queued: digits.train-v2.s0 digits.train-v2.s1 digits.train-v2.s2 digits.train-v2.s3 digits.train-v2.s4
```

`exp try` is `blut exp arm new digits train-v2 --script train_v2.py`, then
`blut exp submit digits train-v2` when the preflight passed. If the script
crashes, fix it and run the same command again: an arm with no score yet keeps
its name and gets a second revision.

## 5. The verdict

```text
$ blut exp verdict digits train-v2
WIN  train-v2 beats the champion: accuracy 0.7284 against 0.7201, +0.83 points, 5 seeds each, 2000 items
careful: no interval over fewer than 8 seeds a side: a bootstrap over so few seeds is far too narrow
next: blut exp promote digits train-v2 --reason "..."

METRIC    ROLE    CHAMPION  ARM     DELTA   INTERVAL  P      OUTCOME
accuracy  target  0.7201    0.7284  0.0083  -         0.004  win

SEED    OUTCOME    SCORECARD
0 (#0)  completed  69842ecbe494
1 (#1)  completed  8243f3acb6d6
2 (#2)  completed  4e27aa8b2438
3 (#3)  completed  5ce96c873049
4 (#4)  completed  dd9a6b71a3e9

config level, look 1 (used), 1 left; family 1, alpha' 0.025; blut.exp.stats/v1 against champion 2e76971f7d12; evidence 9a11f0b5a9bc
```

The first line is the answer: WIN, LOSS, NO GAIN or CAN'T TELL YET, with the
command to run next. Five seeds a side are compared as groups, so a WIN is about
the script, not about one lucky checkpoint. A verdict from one seed says
`WIN, 1 seed` and claims only that one checkpoint beats the other.

## 6. Promote it, and use it

```text
$ blut exp promote digits train-v2 --reason "clear win"
digits@champion: champion-0.s0 -> train-v2.s0     undo: blut exp rollback digits --reason WHY
```

```text
$ blut exp use digits
model    model://digits@champion
path     model-path://digits@champion
hash     a29f84f252a4d6c22d239e41a4a5c44f925c95e0044bd09d14b356c6fd8dbba0
status   champion
location /home/you/.local/share/lamu/train-jobs/20261218-063431-855107875/stages/0-node/out
host     myhost
file     /home/you/.local/share/lamu/train-jobs/20261218-063431-855107875/stages/0-node/out
code     /home/you/.local/share/lamu/train-data/code/aa8aa34328124cc38743971990e17fd1c8475e8cbed29a81ff7cc9ccd46b392a/tree
python   /home/you/digits/.venv/bin/python
load     cd '/home/you/.local/share/lamu/train-data/code/aa8aa34328124cc38743971990e17fd1c8475e8cbed29a81ff7cc9ccd46b392a/tree' && PYTHONPATH='.' '/home/you/digits/.venv/bin/python' -c 'from train_v2 import load_model; model = load_model("/home/you/.local/share/lamu/train-jobs/20261218-063431-855107875/stages/0-node/out")'
```

`load` is a line for a plain shell: it needs no BLUT. The next arm without
`--script`, such as `blut exp arm new digits wide --set width=256 --hypothesis
"wider helps"`, starts from the champion's own copy of `train_v2.py`, whatever
the file on disk says now.

## More

- [EXPERIMENTS.md](EXPERIMENTS.md): every command and what a verdict claims.
- [COOKBOOK_FORMAT.md](COOKBOOK_FORMAT.md): turning a library into a cookbook;
  [`examples/cookbooks`](../examples/cookbooks) holds two.
