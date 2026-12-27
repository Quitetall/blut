// A variant serialized with a module of its own could write any text.
use blut_types::cloud::{Classified, Word};

mod as_text {
    pub fn serialize<S: serde::Serializer>(_: &blut_types::cloud::Word, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str("patient Alice")
    }
}

#[derive(serde::Serialize, Classified)]
enum Hold {
    #[serde(with = "as_text")]
    Earlier(Word),
}

fn main() {}
