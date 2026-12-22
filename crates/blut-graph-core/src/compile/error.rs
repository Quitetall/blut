// SPDX-License-Identifier: AGPL-3.0-or-later
//! The error every compile and registration step returns.

use alloc::string::String;
use core::fmt;

use crate::model::{KernelId, NodeId, Target};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompileError {
    UnsupportedGraphVersion(u32),
    DuplicateNode(NodeId),
    UnknownNode(NodeId),
    UnknownDescriptor(String, u32),
    DuplicateDescriptor(String, u32),
    InvalidDescriptor(String, u32),
    InvalidConfig(NodeId, crate::ConfigError),
    DuplicateKernel(KernelId),
    InvalidKernelContract(KernelId),
    UnknownPort(NodeId, String),
    InvalidPortSize(NodeId, String),
    TypeMismatch(String, String),
    PortCapacityMismatch(NodeId, String, NodeId, String),
    LayoutUnavailable(NodeId, String),
    MissingInput(NodeId, String),
    DuplicateInput(NodeId, String),
    DuplicateInvocation(NodeId, String),
    Cycle,
    CapabilityMissing(String),
    CapabilityUnsupported(String),
    TargetUnsupported(NodeId, Target),
    KernelUnavailable(NodeId, Target),
    ProofMissing(NodeId, String),
    PolicyMissing(NodeId, String),
    FidelityInsufficient(NodeId),
    UnsafeRetry(NodeId),
    SearchLimitExceeded,
    CompileLimitExceeded,
    ResourceOverflow,
    EmptyGraph,
    InvalidGraphContract,
    InvalidState(NodeId),
    InvalidSession,
    /// A feedback edge into this port is malformed, its source port does not
    /// satisfy the port's contract, or its initial value (`Zeroed` or
    /// `ContentId`), which no node produced, requires a proof, policy label or
    /// fidelity that the graph's contract does not provide.
    InvalidFeedback(NodeId, String),
    PortContractMismatch(NodeId, String, NodeId, String),
    /// An input port bound at invocation requires a proof, policy label or
    /// fidelity that the graph's contract does not provide.
    InvocationContractMismatch(NodeId, String),
    UnknownSubgraph(crate::SubgraphId),
    InvalidSubgraph(crate::SubgraphId),
    SubgraphDepthExceeded,
    SubgraphEntryLimitExceeded,
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

#[cfg(feature = "std")]
impl std::error::Error for CompileError {}
