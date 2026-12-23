// A remote definition serializes another type, through functions of its own.
use blut_types::cloud::{Classified, Word};

mod other {
    pub struct Row {
        pub kind: blut_types::cloud::Word,
    }
}

#[derive(serde::Serialize, Classified)]
#[serde(remote = "other::Row")]
struct RowDef {
    kind: Word,
}

fn main() {}
