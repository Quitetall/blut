// A recursive structure of classes builds: the bound on a field that
// names the type itself checks the container, with `()` in its place.
use std::collections::BTreeMap;

use blut_types::cloud::{Classified, Ident, Name, Word};

#[derive(serde::Serialize, Classified)]
#[serde(untagged)]
enum Tree {
    Leaf(Word),
    List(Vec<Tree>),
    Object(BTreeMap<Name<Ident>, Tree>),
    Boxed(Box<Self>),
}

fn main() {
    let tree = Tree::List(vec![Tree::Leaf(blut_types::word!("leaf"))]);
    blut_types::cloud::gatekeeper::check(&tree).unwrap();
    let _ = (Tree::Object(BTreeMap::new()), Tree::Boxed(Box::new(tree)));
}
