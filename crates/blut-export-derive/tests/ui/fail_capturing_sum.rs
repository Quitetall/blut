// A sum draws only on admitted rows: a closure that captures a value from
// outside them is not a `fn` pointer.
use blut_types::cloud::{Admitted, Agg};

fn main() {
    let rows = vec![Admitted::admitted_by_the_boundary(1u64)];
    let outside = 7u64;
    let _ = Agg::sum(&rows, |row| *row + outside);
}
