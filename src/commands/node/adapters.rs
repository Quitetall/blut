// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The stage `node_to_eval_report`: a node's raw per-item scores become an
//! `eval.report` with a scorecard block (docs/SCORECARD.md). It is the only
//! place that turns raw items into a block, so means and digests are computed
//! once.
//!
//! It reads the node's output of kind `blut.items`: one JSON object per line.
//!
//! - `{"id": "...", "scores": {"metric": 0.5, ...}, "cluster": "...", "weight": 2.0}`
//!   is one test item; `cluster` and `weight` are optional.
//! - A line without `id` holds whole-set numbers: `{"scores": {"perplexity": 7.1}}`.
//!   Each is an `opaque` metric with no item scores. The same line may say
//!   which item metrics are weighted means (`"weighted": ["nll"]`) and what the
//!   clusters are (`"cluster_field": "document"`).
//!
//! The items are sorted by id and written as `blut.items/v1` canonical lines;
//! a duplicate id is refused. Each item metric's value is computed from its
//! items: a weighted mean when the items carry weights (all metrics, or the
//! ones `weighted` names), else a mean. `NaN` (as Python's `json` writes it)
//! becomes `null`: attempted and not scorable. An infinite item score is
//! refused.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, anyhow, bail};
use async_trait::async_trait;
use blut_types::cookbook::ITEMS_KIND;
use blut_types::experiment::{
    Aggregate, BlockItems, BlockMetric, ItemLine, SCORECARD_BLOCK_KEY, ScoreStatus, ScorecardBlock,
};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use super::output::{NodeOutput, join_inside, read_output_file};
use crate::artifacts::eval::EvalReport;
use crate::framework::artifact::ContentHash;
use crate::framework::cache::CacheHandle;
use crate::framework::error::StageError;
use crate::framework::resource::Resource;
use crate::framework::stage::{Stage, StageContext};

/// The stage's name.
pub const NODE_TO_EVAL_REPORT: &str = "node_to_eval_report";
/// The items file it writes, beside the report.
pub const ITEMS_FILE: &str = "items.jsonl";
/// The report it writes.
pub const REPORT_FILE: &str = "eval_report.json";

/// Turns a node's `blut.items` output into an `eval.report`.
pub struct NodeToEvalReport;

/// Which output to read.
#[non_exhaustive]
#[derive(
    Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize, schemars::JsonSchema,
)]
#[serde(default, deny_unknown_fields)]
pub struct ItemsReportArgs {
    /// The node's output of kind `blut.items`. `None`: the only one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
}

#[async_trait]
impl Stage for NodeToEvalReport {
    const NAME: &'static str = NODE_TO_EVAL_REPORT;
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];

    type Input = NodeOutput;
    type Output = EvalReport;
    type Args = ItemsReportArgs;

    async fn run(
        &self,
        ctx: &StageContext,
        input: NodeOutput,
        args: &ItemsReportArgs,
    ) -> Result<EvalReport, StageError> {
        let stage_dir = ctx.stage_dir.clone();
        let args = args.clone();
        tokio::task::spawn_blocking(move || report(&input, &args, &stage_dir))
            .await
            .map_err(|e| StageError::Backend(anyhow!("{NODE_TO_EVAL_REPORT}: {e}")))?
            .map_err(|e| StageError::BadInput(format!("{e:#}")))
    }
}

/// Write the items file and the report for `input` into `dir`.
fn report(input: &NodeOutput, args: &ItemsReportArgs, dir: &Path) -> anyhow::Result<EvalReport> {
    let candidates: Vec<_> = input
        .outputs
        .iter()
        .filter(|(name, entry)| {
            entry.kind == ITEMS_KIND && args.output.as_ref().is_none_or(|want| want == *name)
        })
        .collect();
    let (name, entry) = match candidates.as_slice() {
        [one] => *one,
        [] => bail!(
            "the node output in {} has no output of kind {ITEMS_KIND}{}",
            input.path.display(),
            args.output
                .as_ref()
                .map(|n| format!(" named '{n}'"))
                .unwrap_or_default()
        ),
        _ => bail!(
            "the node output in {} has several outputs of kind {ITEMS_KIND}; name one with \
             `output`",
            input.path.display()
        ),
    };
    let file = join_inside(&input.path, &entry.path)?;
    let raw = std::fs::read(&file).with_context(|| format!("read output '{name}'"))?;
    let evaluator = read_output_file(&input.path)?
        .map(|described| described.node)
        .unwrap_or_else(|| NODE_TO_EVAL_REPORT.to_string());
    let built = build(&raw).with_context(|| format!("{} (output '{name}')", file.display()))?;

    std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    if let Some(items) = &built.items_bytes {
        let path = dir.join(ITEMS_FILE);
        std::fs::write(&path, items).with_context(|| format!("write {}", path.display()))?;
    }
    let mut metrics = Map::new();
    metrics.insert(
        SCORECARD_BLOCK_KEY.to_string(),
        serde_json::to_value(&built.block)?,
    );
    let metrics = Value::Object(metrics);
    let path = dir.join(REPORT_FILE);
    // The file is the metric bag itself, so `blut.scorecard` is at its top
    // level, where the scorer reads it (docs/EXPERIMENTS.md, "A scorecard").
    let mut body = serde_json::to_vec_pretty(&metrics)?;
    body.push(b'\n');
    std::fs::write(&path, &body).with_context(|| format!("write {}", path.display()))?;
    Ok(EvalReport::new(
        path,
        evaluator,
        metrics,
        ContentHash::of_bytes(&body),
    ))
}

/// The block, and the canonical items file when there are items.
#[derive(Debug)]
pub(crate) struct Built {
    pub(crate) block: ScorecardBlock,
    pub(crate) items_bytes: Option<Vec<u8>>,
}

/// One score on a raw line.
enum Score {
    Value(f64),
    Null,
    NonFinite(&'static str),
}

/// Turn raw `blut.items` lines into a block and canonical items.
pub(crate) fn build(raw: &[u8]) -> anyhow::Result<Built> {
    let text = std::str::from_utf8(raw).context("the items are not UTF-8")?;
    let mut items: Vec<ItemLine> = Vec::new();
    let mut whole: BTreeMap<String, Score> = BTreeMap::new();
    let mut weighted: Option<Vec<String>> = None;
    let mut cluster_field: Option<String> = None;
    for (n, line) in text.lines().enumerate() {
        let n = n + 1;
        if line.trim().is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(&sentinels(line))
            .with_context(|| format!("line {n} is not a JSON object"))?;
        let Value::Object(mut object) = value else {
            bail!("line {n} is not a JSON object");
        };
        let scores = match object.remove("scores") {
            Some(Value::Object(scores)) => scores,
            Some(_) => bail!("line {n}: `scores` is not an object"),
            None => Map::new(),
        };
        match object.remove("id") {
            Some(Value::String(id)) => {
                items.push(item_line(n, id, scores, &mut object)?);
            }
            Some(_) => bail!("line {n}: `id` is not text"),
            None => {
                for (metric, score) in scores {
                    let score = read_score(&score)
                        .with_context(|| format!("line {n}: {metric} is not a number"))?;
                    if whole.insert(metric.clone(), score).is_some() {
                        bail!("line {n}: whole-set metric {metric} is given twice");
                    }
                }
                match object.remove("weighted") {
                    None => {}
                    Some(Value::Array(names)) => {
                        let names = names
                            .into_iter()
                            .map(|name| match name {
                                Value::String(name) => Ok(name),
                                _ => Err(anyhow!("line {n}: `weighted` lists a non-text name")),
                            })
                            .collect::<anyhow::Result<Vec<_>>>()?;
                        weighted.get_or_insert_with(Vec::new).extend(names);
                    }
                    Some(_) => bail!("line {n}: `weighted` is not a list of metric names"),
                }
                match object.remove("cluster_field") {
                    None => {}
                    Some(Value::String(field)) => cluster_field = Some(field),
                    Some(_) => bail!("line {n}: `cluster_field` is not text"),
                }
                if let Some(key) = object.keys().next() {
                    bail!("line {n}: a line without `id` has an unknown key `{key}`");
                }
            }
        }
    }

    items.sort_by(|a, b| a.id.cmp(&b.id));
    if let Some(pair) = items.windows(2).find(|pair| pair[0].id == pair[1].id) {
        bail!(
            "item {} is there twice; item ids must be unique",
            pair[0].id
        );
    }
    // The checks the engine makes when it reads the file: one set of metrics
    // on every line, weights finite and not negative.
    let table = blut_stats::ItemTable::from_lines(items.clone()).map_err(|e| anyhow!("{e}"))?;

    let with_weight = items.iter().filter(|item| item.weight.is_some()).count();
    if with_weight != 0 && with_weight != items.len() {
        bail!(
            "{with_weight} of {} items have a weight; give every item one, or none",
            items.len()
        );
    }
    let names: Vec<String> = items
        .first()
        .map(|item| item.scores.keys().cloned().collect())
        .unwrap_or_default();
    if let Some(listed) = &weighted
        && let Some(unknown) = listed.iter().find(|name| !names.contains(name))
    {
        bail!("`weighted` names {unknown}, which no item has a score of");
    }
    let mut metrics = BTreeMap::new();
    for name in &names {
        let is_weighted = match &weighted {
            Some(listed) => listed.contains(name),
            None => with_weight > 0,
        };
        if is_weighted && with_weight == 0 {
            bail!("{name} is a weighted mean, but no item has a weight");
        }
        let aggregate = if is_weighted {
            Aggregate::WeightedMean
        } else {
            Aggregate::Mean
        };
        let column = table.scores(name).unwrap_or_default();
        let (mut sum, mut total, mut n) = (0.0f64, 0.0f64, 0u64);
        for (i, score) in column.iter().enumerate() {
            let Some(score) = score else { continue };
            let weight = if is_weighted {
                items[i].weight.unwrap_or(0.0)
            } else {
                1.0
            };
            sum += weight * score;
            total += weight;
            n += 1;
        }
        let metric = if n == 0 || total <= 0.0 {
            BlockMetric::without_value(ScoreStatus::Missing, n, aggregate)
        } else {
            BlockMetric::measured(sum / total, n, aggregate)
        };
        metrics.insert(name.clone(), metric);
    }
    let n_items = items.len() as u64;
    for (name, score) in whole {
        if metrics.contains_key(&name) {
            bail!("{name} has item scores and a whole-set number; give one of them");
        }
        let metric = match score {
            Score::Value(value) => BlockMetric::measured(value, n_items, Aggregate::Opaque),
            Score::Null => {
                BlockMetric::without_value(ScoreStatus::Missing, n_items, Aggregate::Opaque)
            }
            Score::NonFinite(token) => BlockMetric::without_value(
                ScoreStatus::NonFinite {
                    token: token.to_string(),
                },
                n_items,
                Aggregate::Opaque,
            ),
        };
        metrics.insert(name, metric);
    }

    let mut block = ScorecardBlock::new(metrics);
    let mut items_bytes = None;
    if !items.is_empty() {
        let mut bytes = Vec::new();
        let mut ids = String::new();
        for item in &items {
            bytes.extend(CacheHandle::canonical_json_bytes(&serde_json::to_value(
                item,
            )?));
            bytes.push(b'\n');
            ids.push_str(&item.id);
            ids.push('\n');
        }
        let clusters = items.iter().any(|item| item.cluster.is_some());
        let field = cluster_field.or_else(|| clusters.then(|| "cluster".to_string()));
        block = block.with_items(Some(
            BlockItems::new(ITEMS_FILE, hex(&bytes), n_items, hex(ids.as_bytes()))
                .with_cluster_field(field),
        ));
        items_bytes = Some(bytes);
    }
    Ok(Built { block, items_bytes })
}

/// One item line from its raw `id`, `scores` and the rest of its keys.
fn item_line(
    n: usize,
    id: String,
    scores: Map<String, Value>,
    rest: &mut Map<String, Value>,
) -> anyhow::Result<ItemLine> {
    let mut line = ItemLine::new(id.clone(), BTreeMap::new());
    for (metric, score) in scores {
        let score = match read_score(&score) {
            Some(Score::Value(v)) => Some(v),
            Some(Score::Null) => None,
            Some(Score::NonFinite(token)) => bail!(
                "line {n}: item {id} scores {metric} as {token}; give a finite failure value, \
                 or NaN for an item that cannot be scored"
            ),
            None => bail!("line {n}: item {id}: the score of {metric} is not a number"),
        };
        line.scores.insert(metric, score);
    }
    match rest.remove("cluster") {
        None | Some(Value::Null) => {}
        Some(Value::String(cluster)) => line = line.with_cluster(Some(cluster)),
        Some(_) => bail!("line {n}: item {id}: `cluster` is not text"),
    }
    match rest.remove("weight") {
        None | Some(Value::Null) => {}
        Some(weight) => match read_score(&weight) {
            Some(Score::Value(w)) => line = line.with_weight(Some(w)),
            _ => bail!("line {n}: item {id}: `weight` is not a finite number"),
        },
    }
    if let Some(key) = rest.keys().next() {
        bail!("line {n}: item {id} has an unknown key `{key}`");
    }
    Ok(line)
}

fn hex(bytes: &[u8]) -> String {
    faster_hex::hex_string(&Sha256::digest(bytes))
}

const NAN: &str = "\u{0}blut:nan";
const INF: &str = "\u{0}blut:inf";
const NEG_INF: &str = "\u{0}blut:-inf";

/// A score: a number, `null` or Python's `NaN` (both null), or an infinity.
fn read_score(value: &Value) -> Option<Score> {
    match value {
        Value::Null => Some(Score::Null),
        Value::Number(n) => n.as_f64().map(Score::Value),
        Value::String(s) if s == NAN => Some(Score::Null),
        Value::String(s) if s == INF => Some(Score::NonFinite("inf")),
        Value::String(s) if s == NEG_INF => Some(Score::NonFinite("-inf")),
        _ => None,
    }
}

/// `line` with Python's `NaN`, `Infinity` and `-Infinity` outside strings
/// written as marker strings, so a strict JSON parser reads it.
fn sentinels(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut in_string = false;
    let mut escaped = false;
    let mut rest = line;
    while let Some(c) = rest.chars().next() {
        if in_string {
            out.push(c);
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_string = false;
            }
            rest = &rest[c.len_utf8()..];
            continue;
        }
        let replaced = [("-Infinity", NEG_INF), ("Infinity", INF), ("NaN", NAN)]
            .into_iter()
            .find(|(token, _)| rest.starts_with(token));
        if let Some((token, marker)) = replaced {
            out.push_str(&serde_json::to_string(marker).unwrap_or_default());
            rest = &rest[token.len()..];
            continue;
        }
        if c == '"' {
            in_string = true;
        }
        out.push(c);
        rest = &rest[c.len_utf8()..];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXAMPLE_ITEMS: &str = include_str!("../../../tests/contract/items_v1.example.jsonl");
    const EXAMPLE_BLOCK: &str =
        include_str!("../../../tests/contract/scorecard_block_v1.example.json");

    #[test]
    fn unsorted_lines_give_canonical_bytes_and_the_mean() {
        let raw =
            b"{\"id\":\"b\",\"scores\":{\"acc\":0.0}}\n{\"scores\":{\"acc\":1},\"id\":\"a\"}\n";
        let built = build(raw).unwrap();
        let bytes = built.items_bytes.clone().unwrap();
        assert_eq!(
            String::from_utf8(bytes.clone()).unwrap(),
            "{\"id\":\"a\",\"scores\":{\"acc\":1.0}}\n{\"id\":\"b\",\"scores\":{\"acc\":0.0}}\n"
        );
        let acc = &built.block.metrics["acc"];
        assert_eq!(
            (acc.value, acc.n, acc.aggregate),
            (Some(0.5), 2, Aggregate::Mean)
        );
        let items = built.block.items.unwrap();
        assert_eq!(items.n_items, 2);
        assert_eq!(items.ids_sha256, hex(b"a\nb\n"));
        assert_eq!(items.sha256, hex(&bytes));
    }

    #[test]
    fn a_duplicate_id_fails() {
        let raw = b"{\"id\":\"a\",\"scores\":{\"m\":1}}\n{\"id\":\"a\",\"scores\":{\"m\":0}}\n";
        let err = build(raw).unwrap_err().to_string();
        assert!(err.contains("item a is there twice"), "{err}");
    }

    #[test]
    fn a_line_without_an_id_is_opaque_with_no_items() {
        let built =
            build(b"{\"scores\":{\"perplexity\":7.5,\"bad\":NaN,\"inf\":Infinity}}\n").unwrap();
        assert!(built.items_bytes.is_none());
        assert!(built.block.items.is_none());
        let p = &built.block.metrics["perplexity"];
        assert_eq!((p.value, p.aggregate), (Some(7.5), Aggregate::Opaque));
        assert_eq!(built.block.metrics["bad"].status, ScoreStatus::Missing);
        assert_eq!(
            built.block.metrics["inf"].status,
            ScoreStatus::NonFinite {
                token: "inf".into()
            }
        );
    }

    #[test]
    fn a_nan_score_becomes_null_and_leaves_the_mean() {
        let raw = b"{\"id\":\"a\",\"scores\":{\"m\":NaN}}\n{\"id\":\"b\",\"scores\":{\"m\":1.0}}\n{\"id\":\"c\",\"scores\":{\"m\":0.0}}\n";
        let built = build(raw).unwrap();
        let text = String::from_utf8(built.items_bytes.unwrap()).unwrap();
        assert!(
            text.starts_with("{\"id\":\"a\",\"scores\":{\"m\":null}}\n"),
            "{text}"
        );
        let m = &built.block.metrics["m"];
        assert_eq!((m.value, m.n), (Some(0.5), 2));
        // `NaN` inside a string is text, not a score.
        let built = build(b"{\"id\":\"NaN Infinity\",\"scores\":{\"m\":1.0}}\n").unwrap();
        let text = String::from_utf8(built.items_bytes.unwrap()).unwrap();
        assert!(text.contains("\"NaN Infinity\""), "{text}");
        assert!(build(b"{\"id\":\"a\",\"scores\":{\"m\":Infinity}}\n").is_err());
    }

    #[test]
    fn missing_scores_mixed_weights_and_unknown_keys_are_refused() {
        for raw in [
            &b"{\"id\":\"a\",\"scores\":{\"m\":1}}\n{\"id\":\"b\",\"scores\":{}}\n"[..],
            b"{\"id\":\"a\",\"scores\":{\"m\":1},\"weight\":1}\n{\"id\":\"b\",\"scores\":{\"m\":1}}\n",
            b"{\"id\":\"a\",\"scores\":{\"m\":1},\"extra\":1}\n",
            b"{\"scores\":{\"m\":1}}\n{\"id\":\"a\",\"scores\":{\"m\":1}}\n",
        ] {
            assert!(build(raw).is_err(), "{}", String::from_utf8_lossy(raw));
        }
    }

    /// The example of docs/SCORECARD.md: its items, shuffled and written as
    /// raw lines, come back byte for byte, with the example's values.
    #[test]
    fn the_scorecard_example_round_trips() {
        // A Windows checkout may write the example with CRLF line ends.
        let example_items = EXAMPLE_ITEMS.replace("\r\n", "\n");
        let mut lines: Vec<&str> = example_items.lines().collect();
        lines.reverse();
        let mut raw = lines.join("\n");
        raw.push_str(
            "\n{\"scores\":{\"perplexity\":1.7010573018484008},\"weighted\":[\"nll\"],\
             \"cluster_field\":\"document\"}\n",
        );
        let built = build(raw.as_bytes()).unwrap();
        assert_eq!(
            String::from_utf8(built.items_bytes.unwrap()).unwrap(),
            example_items
        );
        let example: ScorecardBlock = serde_json::from_str(EXAMPLE_BLOCK).unwrap();
        assert_eq!(built.block.items, example.items);
        let mut compared = 0;
        for (name, want) in &example.metrics {
            if matches!(want.status, ScoreStatus::Skipped { .. }) {
                assert!(!built.block.metrics.contains_key(name), "{name}");
                continue;
            }
            let got = &built.block.metrics[name];
            assert_eq!(
                (got.value, got.n, got.aggregate, &got.status),
                (want.value, want.n, want.aggregate, &want.status),
                "{name}"
            );
            compared += 1;
        }
        assert_eq!(compared, 4);
    }
}
