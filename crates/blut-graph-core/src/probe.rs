// SPDX-License-Identifier: AGPL-3.0-or-later
//! Unit tests only: counts comparisons of the model's identifiers.
//!
//! Every lookup or scan the compiler and the plan decoder make over nodes,
//! steps, buffers, kernels or feedback edges compares identifiers, whether it
//! goes through an index or walks a list. Counting those comparisons, where a
//! counter a loop updates itself counts only the loops that remember to,
//! holds a test to the work actually done: a scan added later is counted
//! however it is written.

use core::cell::Cell;

std::thread_local! {
    static COMPARISONS: Cell<u64> = const { Cell::new(0) };
}

/// Count one comparison of two identifiers on this thread.
pub(crate) fn compared() {
    COMPARISONS.with(|count| count.set(count.get() + 1));
}

/// Run `f` and count the identifier comparisons it made on this thread.
pub(crate) fn comparisons<T>(f: impl FnOnce() -> T) -> (T, u64) {
    let before = COMPARISONS.with(Cell::get);
    let value = f();
    (value, COMPARISONS.with(Cell::get) - before)
}
