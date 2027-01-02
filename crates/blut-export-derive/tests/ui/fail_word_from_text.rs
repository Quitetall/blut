// A word is fixed when the code is compiled: text read at run time cannot
// become one, leaked to 'static or not. (The text comes from a function of
// this file, so no error points into the standard library's source, which
// only a toolchain with rust-src shows.)
use blut_types::cloud::{Literal, Word};

fn read_at_run_time() -> String {
    std::env::args().next().unwrap_or_default()
}

struct Read;

impl Literal for Read {
    const TEXT: &'static str = read_at_run_time().leak();
}

fn main() {
    let _ = Word::of::<Read>();
}
