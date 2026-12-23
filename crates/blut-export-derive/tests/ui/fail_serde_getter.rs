// A field read through a getter of its own could return any text.
use blut_types::cloud::{Classified, Word};

#[derive(serde::Serialize, Classified)]
struct Row {
    #[serde(getter = "Row::text")]
    kind: Word,
}

fn main() {}
