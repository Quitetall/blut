# Store fixtures (package GOLD)

`registry_v03.sql` and `lineage_v5.sql` are deterministic SQL dumps of the model
registry and the lineage index, written by the 0.3 tree. They are INPUT
fixtures: `tests/golden_exp_surfaces.rs` loads each into a fresh file, opens it
with the current code, and checks that

- the open succeeds and `PRAGMA user_version` is unchanged,
- every original row reads back equal on its original columns,
- the schema only grew: every original table and column is still there with the
  same declared type and nullability.

There is deliberately NO regenerate-and-compare test. Both stores migrate on
every open (`model_registry::open_at`, `LineageDb::open_at`), so any additive
change would fail one.

Dump layout: `PRAGMA user_version`, every table's CREATE in name order, then
indexes in name order, then one INSERT per row by rowid.

Contents: `registry_v03.sql` is the `model_flow` of the test file (2 hashes
registered, `@candidate` promoted twice, rolled back once). `lineage_v5.sql` is
one toy job (`gold-job`: a run, 2 artifacts, 1 edge, 1 metric).

Generated once, from commit `618eff1` (origin/main after PR #170), with

    BLUT_GOLD_OUT=tests/fixtures/stores cargo test --locked -p blut \
      --test golden_exp_surfaces generate_store_fixtures -- --ignored --exact

`datasets_v04.sql` is the dataset registry as the `blut-v0.4.0-alpha.1` release
creates it (`datasets_db::open_at`; the schema is unchanged since
`blut-v0.3.0-alpha.2`), with two synthetic records and no `dataset_refs`, as on
a box that never pinned. `src/custody/schema.rs` (`schema_is_additive`) loads it
and installs the custody tables and triggers over it. It was generated once by
executing that tag's `datasets_db::CREATE_SCHEMA`, read with `git show`, with
Python's `sqlite3`, inserting the two rows, and dumping in the layout above.

Do not regenerate them to make a test pass; a fixture that a new binary cannot
open is the failure this directory exists to catch.
