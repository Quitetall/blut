# Your first experiment

From a plain training script to a verdict: is the new script better than the
one you have? This walks through it with the three files in
[`examples/script-arm`](../examples/script-arm): `train.py`, a digit classifier
in plain PyTorch, `train_v2.py`, the same with two convolution layers, and
`score.py`, which scores a model on the test images.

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
custody: open
custody: open
arm `champion-0`: 5 seed(s) [0, 1, 2, 3, 4] (every listed seed: one trains in about 1 s by its preflight); one seed trains in about 1 s; hard timeout 60 min
trial digits.champion-0.s0: driving it in this process
trial digits.champion-0.s0: train job 20261223-220640-810807893, attempt 1
custody: open
trial digits.champion-0.s0: eval job 20261223-220640-953685024, attempt 1
custody: open
the champion of digits is now 8c52260a1b8a530a99dd40d44cb714b1becd33bcffc01324844f2e80f64fba53
trial digits.champion-0.s0: Completed
trial digits.champion-0.s1: driving it in this process
trial digits.champion-0.s1: train job 20261223-220641-144994310, attempt 1
custody: open
trial digits.champion-0.s1: eval job 20261223-220641-294706948, attempt 1
custody: open
trial digits.champion-0.s1: champion-eval job 20261223-220641-471836296, attempt 1
custody: open
trial digits.champion-0.s1: Completed
trial digits.champion-0.s2: driving it in this process
trial digits.champion-0.s2: train job 20261223-220641-558604914, attempt 1
custody: open
trial digits.champion-0.s2: eval job 20261223-220641-704695193, attempt 1
custody: open
trial digits.champion-0.s2: champion-eval job 20261223-220641-881601706, attempt 1
custody: open
trial digits.champion-0.s2: Completed
trial digits.champion-0.s3: driving it in this process
trial digits.champion-0.s3: train job 20261223-220641-962379111, attempt 1
custody: open
trial digits.champion-0.s3: eval job 20261223-220642-101363256, attempt 1
custody: open
trial digits.champion-0.s3: champion-eval job 20261223-220642-270469450, attempt 1
custody: open
trial digits.champion-0.s3: Completed
trial digits.champion-0.s4: driving it in this process
trial digits.champion-0.s4: train job 20261223-220642-352605754, attempt 1
custody: open
trial digits.champion-0.s4: eval job 20261223-220642-502610547, attempt 1
custody: open
trial digits.champion-0.s4: champion-eval job 20261223-220642-714935298, attempt 1
custody: open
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
custody: open
custody: open
preflight of train-v2: passed
  Note: suite files: score.py
  Note: 300 steps take about 0 s (50 smoke steps × 6: steps is 300, not 50)
arm `train-v2`: 5 seed(s) [0, 1, 2, 3, 4] (every listed seed: one trains in about 1 s by its preflight); one seed trains in about 1 s; hard timeout 60 min
trial digits.train-v2.s0: driving it in this process
trial digits.train-v2.s0: train job 20261223-220643-704002100, attempt 1
custody: open
trial digits.train-v2.s0: eval job 20261223-220643-866172374, attempt 1
custody: open
trial digits.train-v2.s0: champion-eval job 20261223-220644-050931759, attempt 1
custody: open
no verdict on train-v2 yet: trial digits.train-v2.s1 has not finished
trial digits.train-v2.s0: Completed
trial digits.train-v2.s1: driving it in this process
trial digits.train-v2.s1: train job 20261223-220644-402178120, attempt 1
custody: open
trial digits.train-v2.s1: eval job 20261223-220644-553314424, attempt 1
custody: open
trial digits.train-v2.s1: champion-eval job 20261223-220644-739501921, attempt 1
custody: open
no verdict on train-v2 yet: trial digits.train-v2.s2 has not finished
trial digits.train-v2.s1: Completed
trial digits.train-v2.s2: driving it in this process
trial digits.train-v2.s2: train job 20261223-220645-092411589, attempt 1
custody: open
trial digits.train-v2.s2: eval job 20261223-220645-270988493, attempt 1
custody: open
trial digits.train-v2.s2: champion-eval job 20261223-220645-625604007, attempt 1
custody: open
no verdict on train-v2 yet: trial digits.train-v2.s3 has not finished
trial digits.train-v2.s2: Completed
trial digits.train-v2.s3: driving it in this process
trial digits.train-v2.s3: train job 20261223-220645-801598621, attempt 1
custody: open
trial digits.train-v2.s3: eval job 20261223-220646-083267439, attempt 1
custody: open
trial digits.train-v2.s3: champion-eval job 20261223-220646-456188914, attempt 1
custody: open
no verdict on train-v2 yet: trial digits.train-v2.s4 has not finished
trial digits.train-v2.s3: Completed
trial digits.train-v2.s4: driving it in this process
trial digits.train-v2.s4: train job 20261223-220646-628310521, attempt 1
custody: open
trial digits.train-v2.s4: eval job 20261223-220646-898701205, attempt 1
custody: open
trial digits.train-v2.s4: champion-eval job 20261223-220647-253205368, attempt 1
custody: open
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
0 (#0)  completed  13d1374980ff
1 (#1)  completed  434678282e4b
2 (#2)  completed  bc76613620d9
3 (#3)  completed  483c4524ef4f
4 (#4)  completed  93d9b42f7cbf

config level, look 1 (used), 1 left; family 1, alpha' 0.025; blut.exp.stats/v1 against champion 8c52260a1b8a; evidence 3ccbf5d6cd81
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
hash     8ccf84db6f82a9cd66e3b87c07f537efabba94b0b0de5b5b469485ea36173a99
status   champion
location /home/you/.local/share/blut/train-jobs/20261223-220643-704002100/stages/0-node/out
host     myhost
file     /home/you/.local/share/blut/train-jobs/20261223-220643-704002100/stages/0-node/out
code     /home/you/.local/share/blut/train-data/code/aa8aa34328124cc38743971990e17fd1c8475e8cbed29a81ff7cc9ccd46b392a/tree
python   /home/you/digits/.venv/bin/python
load     cd '/home/you/.local/share/blut/train-data/code/aa8aa34328124cc38743971990e17fd1c8475e8cbed29a81ff7cc9ccd46b392a/tree' && PYTHONPATH='.' '/home/you/digits/.venv/bin/python' -c 'from train_v2 import load_model; model = load_model("/home/you/.local/share/blut/train-jobs/20261223-220643-704002100/stages/0-node/out")'
```

`load` is a line for a plain shell: it needs no BLUT. The next arm without
`--script`, such as `blut exp arm new digits wide --set width=256 --hypothesis
"wider helps"`, starts from the champion's own copy of `train_v2.py`, whatever
the file on disk says now.

## More

- [EXPERIMENTS.md](EXPERIMENTS.md): every command and what a verdict claims.
- [COOKBOOK_FORMAT.md](COOKBOOK_FORMAT.md): turning a library into a cookbook;
  [`examples/cookbooks`](../examples/cookbooks) holds two.
