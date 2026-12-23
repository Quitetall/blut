// A field without a class: the text a store handed over.
use blut_types::cloud::{Classified, Word};

#[derive(serde::Serialize, Classified)]
struct Row {
    kind: Word,
    note: String,
}

fn main() {}
