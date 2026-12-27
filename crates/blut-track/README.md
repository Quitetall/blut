# blut-track

The BLUT tracker sidecar: mirrors runs to MLflow (and later other trackers),
reached as `blut track`. It reads the files the engine writes, never the
engine's memory, and every request passes one custody check: a job whose
custody is not open off the machine (a restricted or clinical tenant, an
unparseable tenant, a custody never recorded) sends nothing off it, no names,
no numbers and no metadata.

A metric name, parameter key or project leaves only once the engine judged
it: the sidecar asks `blut export names` (the CLI `[track] blut` names), the
rule every export holds a name it did not choose to, and a name spelling a
withheld record, or not a plain name, is dropped with its value. When the
engine gives no verdict (the CLI is missing, fails, or predates `export
names`), nothing is sent off the machine; the poll reports it, and sends what
it held once the engine answers. A loopback sink still gets everything.

```
blut track run [--once] | sync [--run JOB] [--all] | status [--json] | doctor
```

Configuration (`track.toml`), delivery, custody and what a run looks like in
MLflow: [docs/TRACKING.md](../../docs/TRACKING.md).

A standalone workspace, like `blut-gha` and `blut-metrics`: the engine never
links it, and it links only `blut-types`. Not published.
