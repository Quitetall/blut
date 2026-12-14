# blut-track

The BLUT tracker sidecar: mirrors runs to MLflow (and later other trackers),
reached as `blut track`. It reads the files the engine writes, never the
engine's memory, and every request passes one custody check: a restricted or
unparseable tenant never reaches a sink off the machine.

```
blut track run [--once] | sync [--run JOB] [--all] | status [--json] | doctor
```

Configuration (`track.toml`), delivery, custody and what a run looks like in
MLflow: [docs/TRACKING.md](../../docs/TRACKING.md).

A standalone workspace, like `blut-gha` and `blut-metrics`: the engine never
links it, and it links only `blut-types`. Not published.
