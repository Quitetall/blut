// SPDX-License-Identifier: AGPL-3.0-or-later
//! Unit tests only: counts comparisons of the model's identifiers, and the
//! ports the compiler finds by name through its port index.
//!
//! Every lookup or scan the compiler and the plan decoder make over nodes,
//! steps, buffers, kernels or feedback edges compares identifiers, whether it
//! goes through an index or walks a list. Counting those comparisons, where a
//! counter a loop updates itself counts only the loops that remember to,
//! holds a test to the work actually done: a scan added later is counted
//! however it is written.
//!
//! Port names are strings, whose comparisons nothing here can count. What is
//! counted instead is each port the compiler finds through its index of port
//! names (`compile::ports::PortIndex`): a test holds every edge, feedback
//! edge and invocation input the compile binds to one lookup there, so a
//! binding that finds its port another way, by a scan of the node type's
//! ports, is missing from the count.

use core::cell::Cell;

std::thread_local! {
    static COMPARISONS: Cell<u64> = const { Cell::new(0) };
    static PORT_LOOKUPS: Cell<u64> = const { Cell::new(0) };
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

/// Count one port found by name through the compiler's port index on this
/// thread.
pub(crate) fn looked_up_port() {
    PORT_LOOKUPS.with(|count| count.set(count.get() + 1));
}

/// Run `f` and count the ports it found through the port index on this
/// thread.
pub(crate) fn port_lookups<T>(f: impl FnOnce() -> T) -> (T, u64) {
    let before = PORT_LOOKUPS.with(Cell::get);
    let value = f();
    (value, PORT_LOOKUPS.with(Cell::get) - before)
}
