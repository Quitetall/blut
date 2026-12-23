// Classes, structure of classes, skipped fields and generic fields build.
use std::collections::BTreeMap;

use blut_types::cloud::{Admitted, Agg, Classified, Digest, Measure, Template, Word};
use blut_types::word;

#[derive(serde::Serialize, Classified)]
enum Hold {
    Earlier,
    Rank { at: Agg<u64> },
    Shown(Word),
    #[serde(skip)]
    #[allow(dead_code)]
    Local(String),
}

#[derive(serde::Serialize, Classified)]
#[serde(bound(serialize = "J: serde::Serialize"))]
struct Row<J> {
    job: J,
    kind: Word,
    loss: Option<Measure<f64>>,
    holds: Vec<Hold>,
    counts: BTreeMap<Word, Agg<u64>>,
    digest: Option<Digest>,
    #[serde(skip_serializing)]
    #[allow(dead_code)]
    local: String,
    #[serde(rename = "why", skip_serializing_if = "Option::is_none")]
    why: Option<Template>,
}

fn main() {
    let rows = vec![Admitted::admitted_by_the_boundary((1u64, 0.5f64))];
    let row = Row {
        job: word!("job"),
        kind: word!("stage_end"),
        loss: Some(rows[0].measure(|r| r.1)),
        holds: vec![Hold::Earlier, Hold::Rank { at: Agg::sum(&rows, |r| r.0) }, Hold::Shown(word!("x"))],
        counts: BTreeMap::new(),
        digest: None,
        local: String::from("stays"),
        why: Some(Template::WITHHELD),
    };
    blut_types::cloud::gatekeeper::check(&row).unwrap();
}
