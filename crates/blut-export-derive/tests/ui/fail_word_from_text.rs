// A word is a code literal, never text read at run time.
use blut_types::cloud::Word;

fn main() {
    let read = String::from("patient Alice");
    let _ = Word::new(&read);
}
