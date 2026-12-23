// A word is fixed when the code is compiled: text read at run time cannot
// become one, leaked to 'static or not.
use blut_types::cloud::{Literal, Word};

struct Read;

impl Literal for Read {
    const TEXT: &'static str = std::env::args().next().unwrap().leak();
}

fn main() {
    let _ = Word::of::<Read>();
}
