# Eval reports: the scorecard block and the items file

How an eval stage reports what it measured, so that `blut exp` can compare two
models (docs/EXPERIMENTS.md). It covers two formats: `blut.scorecard-block/v1`
and `blut.items/v1`. The types are in `blut_types::experiment`
(`ScorecardBlock`, `ItemLine`), and two example files are in
[`tests/contract/`](../tests/contract).

Nothing here names a metric or an evaluator. How a metric is called and what its
items are belongs to the cookbook that scores, and to its CONTRACT.md.

## Why per-item scores

With one score per test item, two models can be compared item by item. That
removes the difference between easy and hard items, so one training run a side can
already say which of two checkpoints is better. With one number per model, the
only comparison left is between several seeds of each.

## The block

`EvalReport.metrics["blut.scorecard"]` holds one block. The report's other keys
stay as they are: `EvalReport` has no new field and keeps its schema number.

```json
{
  "schema": "blut.scorecard-block/v1",
  "metrics": { "<name>": { … } },
  "items": { … },
  "comparability": { "<key>": "<value>" }
}
```

Each metric:

| Key | | Meaning |
|---|---|---|
| `status` | required | `"measured"`, `"missing"`, `{"non_finite": {"token": "nan"}}` or `{"skipped": {"reason": "…"}}` |
| `value` | with `"measured"` | a finite number. JSON has none for NaN and infinity: use `non_finite` |
| `n` | required | how many items the value is over |
| `aggregate` | required | `"mean"`, `"weighted_mean"` or `"opaque"`, see below |
| `stderr` | optional | the evaluator's own standard error. It is shown and not used in a test |
| `higher_is_better` | optional | the evaluator's opinion. The experiment's metric policy decides |
| `unit` | optional | for people |

`aggregate` says how the value follows from the item scores:

- `mean` and `weighted_mean`: the value MUST equal the mean of the item scores,
  weighted by each item's `weight`. Compute it from the items and not beside
  them. The engine checks it, with a tolerance of 1e-6 (relative above 1) for
  sums made in 32-bit floats, and refuses the report when it differs.
- `opaque`: the value is not a mean of item scores, for example `exp(mean NLL)` or
  a ratio of sums. Such a metric has no item scores. It can only be compared over
  several seeds.

`items`, absent when there is no items file:

| Key | Meaning |
|---|---|
| `path` | the file, relative to the report's directory |
| `sha256` | SHA-256 of the file's bytes |
| `format` | `"blut.items/v1"` |
| `n_items` | its number of lines |
| `ids_sha256` | SHA-256 of the item ids, each followed by a newline, in file order |
| `cluster_field` | optional: what the clusters are, such as `"document"` |

`comparability` holds what must be equal for two reports to measure the same
thing, such as a task version or a tokenizer digest. Two models are compared only
when every key the experiment declares is present and equal on both sides, and
every key that both have is equal. The engine adds the code identity of the eval
job itself, as `blut.eval_code`.

## The items file

One JSON object per line, one line per test item:

```json
{"cluster":"a","id":"doc-00000","scores":{"accuracy":1.0,"nll":0.5},"weight":4.0}
```

| Key | | Meaning |
|---|---|---|
| `id` | required | the item. Opaque, unique in the file, and the same for every model |
| `scores` | required | metric name to score, for every metric that has item scores |
| `weight` | for `weighted_mean` | the item's weight, not negative. `mean` ignores it |
| `cluster` | optional | the group the item belongs to, when items are not independent |

Rules:

- The lines are sorted by `id`, in byte order.
- A line is
  `json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)` and a
  newline, so the same scores give the same bytes and the same digest. The last
  line ends with a newline too.
- Every item is there. An item the model failed on gets the score a failure is
  worth, such as 0 for accuracy. Leaving it out would let a model improve its mean
  by failing.
- `null` means that the item was attempted and cannot be scored, for example
  because a judge gave no answer. It counts neither in the value nor in `n`. A
  target or guardrail metric with a `null` cannot be compared, so prefer a failure
  value.
- Item ids must not depend on the model, on the order of scoring, or on a run. Two
  models are paired only when `ids_sha256` is equal.

## One measurement, one scorecard

The engine turns the block into a scorecard and names it by what was measured: the
checkpoint, the suite, the comparability map and the metrics with their item files
(docs/EXPERIMENTS.md, D13). The eval job is not part of the name. So:

- running the same eval again, with the same result, links the scorecard that is
  there. Nothing is measured twice;
- when the same checkpoint on the same suite gives a different result, the first
  one stays. A judge with noise in it cannot be asked again until it gives a better
  score.

## The examples

[`scorecard_block_v1.example.json`](../tests/contract/scorecard_block_v1.example.json)
and [`items_v1.example.jsonl`](../tests/contract/items_v1.example.jsonl) belong
together: four items in two clusters, a mean, a mean with one unscorable item, a
weighted mean, an opaque metric and a skipped one. The block file is
`json.dumps(block, sort_keys=True, indent=2, allow_nan=False)` and a newline. A
writer in any language is right when it reproduces both files byte for byte.
