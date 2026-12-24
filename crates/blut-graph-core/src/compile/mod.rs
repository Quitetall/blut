// SPDX-License-Identifier: AGPL-3.0-or-later
//! Semantic graph compilation: registry, validation, semantic passes, physical
//! lowering and content identity.

mod buffers;
mod compiler;
mod contracts;
mod conversion;
mod error;
mod feedback;
mod fusion;
mod identity;
mod lower;
mod passes;
mod ports;
mod registry;
mod subgraph;
#[cfg(test)]
mod test_support;

pub use compiler::{CompileLimits, Compiler};
pub use error::CompileError;
pub use identity::subgraph_identity;
pub use registry::KernelRegistry;

pub(crate) use contracts::{
    compiled_port_contract_satisfies, valid_port_contract, valid_state_contract,
};
pub(crate) use identity::hash_plan;
