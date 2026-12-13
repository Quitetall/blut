# Fixtures of tests/exp_arms.rs

- `digits/experiment.toml`: a recipe experiment over the test's toy cookbook.
- `new_dry_run_v1.json`: what `blut exp arm new … --dry-run --json` prints for
  the arm `wide` (`--set width=8`) of `digits`, from `@champion`, the champion
  being the checkpoint of job `job-champ`. The test fixes the clock and the
  author. There is no bless switch: a mismatch prints the actual text, and a
  change to this file is a change to the output.
