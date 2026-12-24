// SPDX-License-Identifier: AGPL-3.0-or-later
//! Each node's ports, found by name through an index built once per compile.

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use super::error::CompileError;
use crate::model::{NodeDescriptor, NodeId, PortDescriptor, PortRef};

/// The positions of one node type's ports, by name. A registered type's port
/// names are unique on each side (`KernelRegistry::register_descriptor`); were
/// one repeated, the first would be found, as a scan from the front finds it.
struct TypePorts<'a> {
    descriptor: &'a NodeDescriptor,
    inputs: BTreeMap<&'a str, usize>,
    outputs: BTreeMap<&'a str, usize>,
}

impl<'a> TypePorts<'a> {
    fn new(descriptor: &'a NodeDescriptor) -> Self {
        let index = |ports: &'a [PortDescriptor]| {
            let mut names = BTreeMap::new();
            for (position, port) in ports.iter().enumerate() {
                names.entry(port.name.as_str()).or_insert(position);
            }
            names
        };
        Self {
            descriptor,
            inputs: index(&descriptor.inputs),
            outputs: index(&descriptor.outputs),
        }
    }
}

/// Each node's ports by name: one index per node type the graph uses, built
/// once per compile. Binding an edge, a feedback edge or an invocation input to
/// its port costs a logarithm of the type's ports. A scan of the type's port
/// list cost one comparison per port, so a node type with many ports, bound by
/// as many edges, was quadratic to compile, and the lowering repeated that for
/// every candidate.
pub(super) struct PortIndex<'a> {
    types: Vec<TypePorts<'a>>,
    /// Each node's position in `types`.
    of_node: BTreeMap<NodeId, usize>,
}

impl<'a> PortIndex<'a> {
    pub(super) fn new(descriptors: &BTreeMap<NodeId, &'a NodeDescriptor>) -> Self {
        let mut types = Vec::new();
        let mut of_type: BTreeMap<(&'a str, u32), usize> = BTreeMap::new();
        let mut of_node = BTreeMap::new();
        for (node, descriptor) in descriptors {
            let position = *of_type
                .entry((descriptor.type_name.as_str(), descriptor.version))
                .or_insert_with(|| {
                    types.push(TypePorts::new(descriptor));
                    types.len() - 1
                });
            of_node.insert(*node, position);
        }
        Self { types, of_node }
    }

    fn of(&self, node: NodeId, port: &str) -> Result<&TypePorts<'a>, CompileError> {
        // Unit tests count each port found here (`crate::probe`), and hold a
        // compile to one lookup per binding: a binding that scans its node
        // type's ports instead is missing from the count.
        #[cfg(test)]
        crate::probe::looked_up_port();
        self.of_node
            .get(&node)
            .map(|position| &self.types[*position])
            .ok_or_else(|| CompileError::UnknownPort(node, port.to_string()))
    }

    /// The position of `node`'s input `port` among its type's inputs, and the
    /// port's contract.
    pub(super) fn input(
        &self,
        node: NodeId,
        port: &str,
    ) -> Result<(usize, &'a PortDescriptor), CompileError> {
        let ports = self.of(node, port)?;
        ports
            .inputs
            .get(port)
            .map(|position| (*position, &ports.descriptor.inputs[*position]))
            .ok_or_else(|| CompileError::UnknownPort(node, port.to_string()))
    }

    /// The position of `node`'s output `port` among its type's outputs, and
    /// the port's contract.
    pub(super) fn output(
        &self,
        node: NodeId,
        port: &str,
    ) -> Result<(usize, &'a PortDescriptor), CompileError> {
        let ports = self.of(node, port)?;
        ports
            .outputs
            .get(port)
            .map(|position| (*position, &ports.descriptor.outputs[*position]))
            .ok_or_else(|| CompileError::UnknownPort(node, port.to_string()))
    }
}

/// The position of `port` among a step's `names`, given its position among its
/// node type's ports. A semantic step copies its first node's inputs and its
/// last node's outputs in order (`fusion::semantic_region`), so for those the
/// two positions agree; the name is checked, and a step that does not carry
/// the node's ports fails with `UnknownPort`. A feedback edge's nodes are never
/// fused, so their steps always carry them.
pub(super) fn step_port(
    names: &[String],
    position: usize,
    port: &PortRef,
) -> Result<usize, CompileError> {
    if names.get(position) == Some(&port.port) {
        Ok(position)
    } else {
        Err(CompileError::UnknownPort(port.node, port.port.clone()))
    }
}
