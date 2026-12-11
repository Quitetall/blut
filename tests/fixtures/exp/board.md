# Experiment digits

- **experiment**: digits (tenant default)
- **model**: digits, trained by recipe train_digits
- **champion**: a0a0a0a0a0a0, arm conv seed 0, since 2026-12-01 10:18:20Z, suite 5a5a5a5a5a5a (promote)
- **policy**: promotion approve, level auto
  - accuracy target maximize, min effect 0.01
  - latency guardrail minimize, margin 5ms
- **budget**: GPU 29m20s spent, 1h00m reserved, limit 10h00m; wall 29m20s spent, limit 1d00h
- **ledger**: 1 malformed line, 1 line of a later version skipped

| ARM | STATE | VERDICT | JOB | HELD BY | ELAPSED | NOTE |
|---|---|---|---|---|---|---|
| conv | promoted | WIN, 1 seed | - | - | - | a convolution sees the strokes; preflight passed; code c0dec0dec0de |
| s0 | scored | accuracy 0.9375 | 20261201-101100-000000002 | - | 1m00s | eval, completed, on gpu-1, lab run-17 |
| s1 | stopped | - | 20261201-100400-000000006 | - | 5m00s | train, early_stopped, on gpu-1 |
| s2 | running | - | 20261201-103000-000000007 | - | 29m59s | train, estimate no history (0 of 3 samples), on gpu-1, priority 2, project vision |
| ctrl (control) | scored | REPORTED (stale) | - | - | - | the champion's config again |
| s0 | scored | accuracy 0.8125 | 20261201-101200-000000004 | - | 1m00s | eval, completed, on gpu-1 |
| wide | killed | - | - | - | - | diverged at seed 0 |
| s0 | failed | - | 20261201-100300-000000005 | - | 3m20s | train, diverged, on gpu-1 |
| s1 | awaiting_approval | - | - | - | - | - |
