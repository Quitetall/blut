# blut-stats

The statistics behind `blut exp` verdicts: it compares the scorecards of a
challenger with those of a champion and says whether the challenger is better,
worse, as good, or whether the data cannot tell.

It reads and returns [`blut-types`](https://crates.io/crates/blut-types) values.
It does no I/O and reads no clock and no environment, and the same input gives
the same bits on every platform.

Part of [BLUT](https://github.com/Quitetall/blut). What the tests mean and when
they apply is in `docs/EXPERIMENTS.md` there.

This version is a skeleton: it exports the algorithm tag and nothing else.

License: AGPL-3.0-or-later.
