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

**Custody.** Each job BLUT starts prints its custody first
([EXPORT_BOUNDARY.md](EXPORT_BOUNDARY.md)): `open` when everything it reads is
known to be open data, else `restricted` and the first reasons. The jobs below
are restricted: the hashes they are given of the project's code, its data and
its environment are known to no registry (`unknown-hash`), the project folder
is not a declared open root (`unknown-path`), and an eval reads a restricted
training job (`withheld-job`). A restricted job runs the same; its results
stay on this machine. `blut export why JOB` lists every reason.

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
custody: restricted (unknown-hash, unknown-path, unknown-hash; blut export why 20261224-085009-357012594)
custody: restricted (withheld-job, unknown-hash, withheld-job; blut export why 20261224-085009-890821063)
arm `champion-0`: 5 seed(s) [0, 1, 2, 3, 4] (every listed seed: one trains in about 1 s by its preflight); one seed trains in about 1 s; hard timeout 60 min
trial digits.champion-0.s0: driving it in this process
trial digits.champion-0.s0: train job 20261224-085010-455597521, attempt 1
custody: restricted (unknown-hash, unknown-path, unknown-hash; blut export why 20261224-085010-455597521)
trial digits.champion-0.s0: eval job 20261224-085011-080899858, attempt 1
custody: restricted (withheld-job, unknown-hash, withheld-job; blut export why 20261224-085011-080899858)
the champion of digits is now 0e59701a3996e985cc9346b7c6c96072c9221b670a0ca474fb2febb0063981ea
trial digits.champion-0.s0: Completed
trial digits.champion-0.s1: driving it in this process
trial digits.champion-0.s1: train job 20261224-085012-028541646, attempt 1
custody: restricted (unknown-hash, unknown-path, unknown-hash; blut export why 20261224-085012-028541646)
trial digits.champion-0.s1: eval job 20261224-085012-536595028, attempt 1
custody: restricted (withheld-job, unknown-hash, withheld-job; blut export why 20261224-085012-536595028)
trial digits.champion-0.s1: champion-eval job 20261224-085013-241044127, attempt 1
custody: restricted (withheld-job, unknown-hash, withheld-job; blut export why 20261224-085013-241044127)
trial digits.champion-0.s1: Completed
trial digits.champion-0.s2: driving it in this process
trial digits.champion-0.s2: train job 20261224-085013-609682222, attempt 1
custody: restricted (unknown-hash, unknown-path, unknown-hash; blut export why 20261224-085013-609682222)
trial digits.champion-0.s2: eval job 20261224-085014-093056331, attempt 1
custody: restricted (withheld-job, unknown-hash, withheld-job; blut export why 20261224-085014-093056331)
trial digits.champion-0.s2: champion-eval job 20261224-085014-858958114, attempt 1
custody: restricted (withheld-job, unknown-hash, withheld-job; blut export why 20261224-085014-858958114)
trial digits.champion-0.s2: Completed
trial digits.champion-0.s3: driving it in this process
trial digits.champion-0.s3: train job 20261224-085015-249183160, attempt 1
custody: restricted (unknown-hash, unknown-path, unknown-hash; blut export why 20261224-085015-249183160)
trial digits.champion-0.s3: eval job 20261224-085016-029923455, attempt 1
custody: restricted (withheld-job, unknown-hash, withheld-job; blut export why 20261224-085016-029923455)
trial digits.champion-0.s3: champion-eval job 20261224-085016-739833891, attempt 1
custody: restricted (withheld-job, unknown-hash, withheld-job; blut export why 20261224-085016-739833891)
trial digits.champion-0.s3: Completed
trial digits.champion-0.s4: driving it in this process
trial digits.champion-0.s4: train job 20261224-085016-997208900, attempt 1
custody: restricted (unknown-hash, unknown-path, unknown-hash; blut export why 20261224-085016-997208900)
trial digits.champion-0.s4: eval job 20261224-085017-254419968, attempt 1
custody: restricted (withheld-job, unknown-hash, withheld-job; blut export why 20261224-085017-254419968)
trial digits.champion-0.s4: champion-eval job 20261224-085017-544626347, attempt 1
custody: restricted (withheld-job, unknown-hash, withheld-job; blut export why 20261224-085017-544626347)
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
custody: restricted (unknown-hash, unknown-path, unknown-hash; blut export why 20261224-085018-102565578)
custody: restricted (withheld-job, unknown-hash, withheld-job; blut export why 20261224-085018-259792068)
preflight of train-v2: passed
  Note: suite files: score.py
  Note: 300 steps take about 0 s (50 smoke steps × 6: steps is 300, not 50)
arm `train-v2`: 5 seed(s) [0, 1, 2, 3, 4] (every listed seed: one trains in about 1 s by its preflight); one seed trains in about 1 s; hard timeout 60 min
trial digits.train-v2.s0: driving it in this process
trial digits.train-v2.s0: train job 20261224-085018-702780764, attempt 1
custody: restricted (unknown-hash, unknown-path, unknown-hash; blut export why 20261224-085018-702780764)
trial digits.train-v2.s0: eval job 20261224-085018-925397508, attempt 1
custody: restricted (withheld-job, unknown-hash, withheld-job; blut export why 20261224-085018-925397508)
trial digits.train-v2.s0: champion-eval job 20261224-085019-212333213, attempt 1
custody: restricted (withheld-job, unknown-hash, withheld-job; blut export why 20261224-085019-212333213)
no verdict on train-v2 yet: trial digits.train-v2.s1 has not finished
trial digits.train-v2.s0: Completed
trial digits.train-v2.s1: driving it in this process
trial digits.train-v2.s1: train job 20261224-085019-675133363, attempt 1
custody: restricted (unknown-hash, unknown-path, unknown-hash; blut export why 20261224-085019-675133363)
trial digits.train-v2.s1: eval job 20261224-085019-951767552, attempt 1
custody: restricted (withheld-job, unknown-hash, withheld-job; blut export why 20261224-085019-951767552)
trial digits.train-v2.s1: champion-eval job 20261224-085020-345089692, attempt 1
custody: restricted (withheld-job, unknown-hash, withheld-job; blut export why 20261224-085020-345089692)
no verdict on train-v2 yet: trial digits.train-v2.s2 has not finished
trial digits.train-v2.s1: Completed
trial digits.train-v2.s2: driving it in this process
trial digits.train-v2.s2: train job 20261224-085020-953236768, attempt 1
custody: restricted (unknown-hash, unknown-path, unknown-hash; blut export why 20261224-085020-953236768)
trial digits.train-v2.s2: eval job 20261224-085021-143670261, attempt 1
custody: restricted (withheld-job, unknown-hash, withheld-job; blut export why 20261224-085021-143670261)
trial digits.train-v2.s2: champion-eval job 20261224-085021-468596323, attempt 1
custody: restricted (withheld-job, unknown-hash, withheld-job; blut export why 20261224-085021-468596323)
no verdict on train-v2 yet: trial digits.train-v2.s3 has not finished
trial digits.train-v2.s2: Completed
trial digits.train-v2.s3: driving it in this process
trial digits.train-v2.s3: train job 20261224-085021-665546702, attempt 1
custody: restricted (unknown-hash, unknown-path, unknown-hash; blut export why 20261224-085021-665546702)
trial digits.train-v2.s3: eval job 20261224-085021-901840602, attempt 1
custody: restricted (withheld-job, unknown-hash, withheld-job; blut export why 20261224-085021-901840602)
trial digits.train-v2.s3: champion-eval job 20261224-085022-258007590, attempt 1
custody: restricted (withheld-job, unknown-hash, withheld-job; blut export why 20261224-085022-258007590)
no verdict on train-v2 yet: trial digits.train-v2.s4 has not finished
trial digits.train-v2.s3: Completed
trial digits.train-v2.s4: driving it in this process
trial digits.train-v2.s4: train job 20261224-085022-410717920, attempt 1
custody: restricted (unknown-hash, unknown-path, unknown-hash; blut export why 20261224-085022-410717920)
trial digits.train-v2.s4: eval job 20261224-085022-647030057, attempt 1
custody: restricted (withheld-job, unknown-hash, withheld-job; blut export why 20261224-085022-647030057)
trial digits.train-v2.s4: champion-eval job 20261224-085022-967201364, attempt 1
custody: restricted (withheld-job, unknown-hash, withheld-job; blut export why 20261224-085022-967201364)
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
0 (#0)  completed  e1e6d9667328
1 (#1)  completed  4bea2365b9e7
2 (#2)  completed  da6c69b47a41
3 (#3)  completed  9cd8a3cc5ea0
4 (#4)  completed  bc6251c536d4

config level, look 1 (used), 1 left; family 1, alpha' 0.025; blut.exp.stats/v1 against champion 0e59701a3996; evidence 12fed835e2c7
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
hash     09a1dfdf9823f8afc4b4c2bd62e1de0fa59bd49a9670bedbda7a96f314d21565
status   champion
location /home/you/.local/share/blut/train-jobs/20261224-085018-702780764/stages/0-node/out
host     myhost
file     /home/you/.local/share/blut/train-jobs/20261224-085018-702780764/stages/0-node/out
code     /home/you/.local/share/blut/train-data/code/aa8aa34328124cc38743971990e17fd1c8475e8cbed29a81ff7cc9ccd46b392a/tree
python   /home/you/digits/.venv/bin/python
load     cd '/home/you/.local/share/blut/train-data/code/aa8aa34328124cc38743971990e17fd1c8475e8cbed29a81ff7cc9ccd46b392a/tree' && PYTHONPATH='.' '/home/you/digits/.venv/bin/python' -c 'from train_v2 import load_model; model = load_model("/home/you/.local/share/blut/train-jobs/20261224-085018-702780764/stages/0-node/out")'
```

`load` is a line for a plain shell: it needs no BLUT. The next arm without
`--script`, such as `blut exp arm new digits wide --set width=256 --hypothesis
"wider helps"`, starts from the champion's own copy of `train_v2.py`, whatever
the file on disk says now.

## More

- [EXPERIMENTS.md](EXPERIMENTS.md): every command and what a verdict claims.
- [COOKBOOK_FORMAT.md](COOKBOOK_FORMAT.md): turning a library into a cookbook;
  [`examples/cookbooks`](../examples/cookbooks) holds two.
