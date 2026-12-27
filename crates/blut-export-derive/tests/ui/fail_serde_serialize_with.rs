// A field serialized with a function of its own could write any text.
use blut_types::cloud::{Classified, Word};

fn as_text<S: serde::Serializer>(_: &Word, s: S) -> Result<S::Ok, S::Error> {
    s.serialize_str("patient Alice")
}

#[derive(serde::Serialize, Classified)]
struct Row {
    #[serde(serialize_with = "as_text")]
    kind: Word,
}

fn main() {}
