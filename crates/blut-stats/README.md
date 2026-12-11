# blut-stats

The statistics behind `blut exp` verdicts: it compares the scorecards of a
challenger with those of a champion and says whether the challenger is better,
worse, as good, or whether the data cannot tell.

It reads and returns [`blut-types`](https://crates.io/crates/blut-types) values.
It does no I/O and reads no clock and no environment, and the same input gives
the same bits on every platform.

Part of [BLUT](https://github.com/Quitetall/blut). What the tests mean and when
they apply is in `docs/EXPERIMENTS.md` there (section 9, EX-stats).

## Use

```rust,ignore
use blut_stats::{evaluate, ArmEvidence, ChampionEvidence, SeedEvidence};

let champion = ChampionEvidence::new(SeedEvidence::scored(0, 0, champion_card))
    .with_config_seeds(champion_config_seeds);
let arm = ArmEvidence::new(arm_seeds); // declared order; seed 0 is promotable
let evaluation = evaluate(&metric_set, &champion, &arm, &declared_keys, look)?;
```

`Evaluation` holds one `MetricVerdict` per metric, the seed rows, the
`Decision`, the level used, the effective alpha and whether the verdict uses a
look. Per-item scores come in as `ItemTable::parse_jsonl(bytes)` of a
`blut.items/v1` file, keyed by the metric's name in the scorecard.

`seed_permutation(a, b, Alternative, resamples, seed)` is the seed-level test on
its own.

## What it computes

- **Checkpoint level**: a paired sign-flip test over items (or clusters) of the
  first seed's checkpoint against the champion's. The statistic is the
  studentized (weighted) mean difference; exact up to 16 units, else Monte Carlo
  with `p = (1 + #)/(B + 1)`.
- **Config level**: a permutation test of the difference in seed means; exact up
  to 200 000 labellings.
- Holm's adjustment over targets under `target_rule = "any"`; none under `"all"`.
  Each target and look runs at `alpha / max_looks / family_size`.
- Win, Loss, Trivial and Tie follow from one-sided tests against 0 and against
  the target's `min_effect`; guardrails pass or fail against their margin.
- Percentile bootstrap intervals; at config level only with 8 or more seeds a
  side.
- `Needs`: the items or seeds a side that would settle an indeterminate verdict.

Every transcendental function comes from `libm`; a test fails on any standard
library call in `src/`. `tests/goldens/evaluation_v1.json` records `ALGO` and a
set of evaluations, and is reproduced byte for byte on Linux and Windows. A
change to any number this crate returns bumps `ALGO`.

## Calibration

`src/calibration.rs` simulates thousands of comparisons and checks the false
promotion rates (A/A, five targets under Holm, guardrails at their margin,
clusters, config level, repeated looks, a generated family of 16 arms, the
production 9999 resamples) against exact binomial bounds, the power of the
sample sizes `Needs` states, and that five wrong analyses are caught.

Harness wall time, measured on 2026-12-11 with Rust 1.100.1 and
`heavy cargo test --locked -p blut-stats` (the debug profile, which builds this
crate at `opt-level = 3`) on a shared 32-thread host: the unit and calibration
binary finished in 1.9 s (load 27), and in 9.2 s run one test at a time
(`-- --test-threads 1`, load 66); the slowest single test took 1.4 s. Each test
prints its time (`calibration <name>: <time>`) and its counts against their
bounds (`count <what>: <n> of <sims>, bound <b>`). Times are never asserted.

License: AGPL-3.0-or-later.
