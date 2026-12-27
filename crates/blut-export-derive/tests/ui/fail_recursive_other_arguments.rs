// A generic recursive structure is still held to classes: the type with
// other generic arguments than its own is another type, bound as written,
// so a naked `String` cannot ride in it inside a classified `Tree<Word>`.
use blut_types::cloud::{Classified, Word};

#[derive(serde::Serialize, Classified)]
#[serde(untagged)]
enum Tree<T> {
    Leaf(T),
    Smuggle(Box<Tree<String>>),
}

fn main() {
    fn emit<C: Classified>(_: &C) {}
    emit(&Tree::<Word>::Smuggle(Box::new(Tree::Leaf("patient Alice".to_string()))));
}
