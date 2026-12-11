# Synthetic queue record (P141-estimate, #141)

A hand-built record in the shape the host ledger and the executor write,
replayed by `tests/queue_estimate_replay.rs`. The real recorded replay lands
next to it as `recorded/` (REL-blut).

The host (`broker.toml`): 64 cores, 128 GiB, no GPU, a two-slot `build`
pool, ageing every 300 s, backfill on.

- 12:00:00Z onwards, every 10 s: eight batch jobs, each a `cargo build` node
  (4 cores, 8 GiB, one `build` slot, 417-426 s). The even jobs also run a
  `cargo test` node (2 cores, 4 GiB, 77-95 s) after their build, backfilled
  at once. Builds run two at a time, first come first served.
- 12:01:05Z: a ci job whose `ci suite` node (2 cores, 4 GiB, 300 s) is held
  by the ambient rule `load-high` until the load drops at 12:25:00Z.

Files:

- `admission/events.jsonl`: the ledger's hold, admit and release records;
- `jobs/<id>/`: `plan.json`, `launch.json`, `provenance.json`, `state` and
  `status.jsonl` of each job;
- `durations.jsonl`: the duration history after the record: older runs
  (12 builds, 1 test, 5 ci suites) and one sample per finished node of the
  record. A replay at T keeps the samples finished by T.
