// A measure of a row is a number of that row only.
use blut_types::cloud::Admitted;

fn main() {
    let row = Admitted::admitted_by_the_boundary((1u64, 2u64));
    let secret = 42u64;
    let _ = row.measure(|_| secret);
}
