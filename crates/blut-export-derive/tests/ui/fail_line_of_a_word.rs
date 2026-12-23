// A status line names its job by an admitted id, never by a word or text.
use blut_types::cloud::{ExportLine, Vocabulary};

struct Stages;

impl Vocabulary for Stages {
    fn contains(&self, word: &str) -> bool {
        word == "train"
    }
}

fn main() {
    let _ = ExportLine::of(blut_types::word!("job"), &Default::default(), &Stages);
}
