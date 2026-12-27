// A recursive structure is still held to classes: a container of itself
// keyed by text does not build.
use std::collections::BTreeMap;

use blut_types::cloud::{Classified, Word};

#[derive(serde::Serialize, Classified)]
#[serde(untagged)]
enum Tree {
    Leaf(Word),
    Object(BTreeMap<String, Tree>),
}

fn main() {}
