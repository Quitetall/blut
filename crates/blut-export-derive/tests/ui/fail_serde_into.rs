// A type serialized as another type (here, text) leaves its classes behind.
use blut_types::cloud::{Classified, Word};

#[derive(Clone, serde::Serialize, Classified)]
#[serde(into = "String")]
struct Row {
    kind: Word,
}

impl From<Row> for String {
    fn from(_: Row) -> String {
        "patient Alice".into()
    }
}

fn main() {}
